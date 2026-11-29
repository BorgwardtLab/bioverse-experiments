#!/usr/bin/env python3
"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

For every PDB chain in the ProteinInvBench CATH 4.2 chain set, resolve the
CATH 4.2 domain(s) of that chain, project their SEQRES boundaries through
SIFTS onto UniProt residue numbers, and crop the matching AlphaFold
Swiss-Prot v4 structure (or, if absent locally, the AlphaFold API structure)
to those UniProt ranges. Chains for which no domain, UniProt accession, or
AlphaFold structure can be resolved are dropped.

Only the fixed 100-chain subsample under raw/ is used; no network access and
no additional archives are read.
"""

import csv
import gzip
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(REPO_ROOT, "raw")

CHAIN_SET_PATH = os.path.join(RAW, "ProteinInvBench", "data", "cath4.2", "chain_set.jsonl")
SPLITS_PATH = os.path.join(RAW, "ProteinInvBench", "data", "cath4.2", "chain_set_splits.json")
SIFTS_PATH = os.path.join(RAW, "SIFTS", "pdb_chain_uniprot.csv")
CATH_BOUNDARIES_PATH = os.path.join(
    RAW, "CATH", "v4_2_0", "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
)
AF_LOCAL_DIR = os.path.join(RAW, "AlphaFoldDB", "v4", "swissprot_pdb")
AF_API_DIR = os.path.join(RAW, "AlphaFoldDB", "api")

OUTPUT_PATH = os.path.join(REPO_ROOT, "dataset_manifest.jsonl")

SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}

AF_LOCAL_RE = re.compile(r"^AF-(?P<acc>[^-]+)-F1-model_v\d+\.pdb\.gz$")
AF_API_RE = re.compile(r"^AF-(?P<acc>[^-]+)-F1-model_v\d+\.pdb$")


def load_chain_set(path):
    names = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            names.append(rec["name"])
    return names


def load_splits(path):
    with open(path) as fh:
        raw_splits = json.load(fh)
    name_to_split = {}
    for raw_split_name, names in raw_splits.items():
        split = SPLIT_NAME_MAP[raw_split_name]
        for name in names:
            name_to_split[name] = split
    return name_to_split


def load_cath_boundaries(path):
    """Return {(pdbid, chain): [(start, end), ...]} merging all CATH domain
    numbers that belong to the same PDB chain, sorted and with any
    contiguous/overlapping segments coalesced."""
    per_domain = {}
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            domain_id, ranges_str = line.split("\t")
            ranges = []
            for seg in ranges_str.split(","):
                a, b = seg.split("-")
                ranges.append((int(a), int(b)))
            per_domain[domain_id] = ranges

    by_chain = {}
    for domain_id, ranges in per_domain.items():
        pdbid = domain_id[:4]
        chain = domain_id[4]
        by_chain.setdefault((pdbid, chain), []).extend(ranges)

    merged = {}
    for key, ranges in by_chain.items():
        merged[key] = coalesce_ranges(ranges)
    return merged


def coalesce_ranges(ranges):
    """Sort and merge overlapping/adjacent inclusive [start, end] ranges."""
    ordered = sorted(ranges)
    out = []
    for start, end in ordered:
        if out and start <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def load_sifts(path):
    """Return {(pdbid, chain): [segment, ...]} where each segment is a dict
    with res_beg/res_end/sp_beg/sp_end/sp_primary (all 1-based, inclusive)."""
    by_chain = {}
    with open(path) as fh:
        pos = fh.tell()
        first = fh.readline()
        if not first.startswith("#"):
            # No leading comment line; the first line is the real header.
            fh.seek(pos)
        reader = csv.DictReader(fh)
        for row in reader:
            pdbid = row["PDB"].strip()
            chain = row["CHAIN"].strip()
            if row["RES_BEG"] in ("", None) or row["RES_END"] in ("", None):
                continue
            seg = {
                "res_beg": int(row["RES_BEG"]),
                "res_end": int(row["RES_END"]),
                "sp_beg": int(row["SP_BEG"]),
                "sp_end": int(row["SP_END"]),
                "sp_primary": row["SP_PRIMARY"].strip(),
            }
            by_chain.setdefault((pdbid, chain), []).append(seg)
    return by_chain


def project_ranges_to_uniprot(domain_ranges, sifts_segments):
    """Project each SEQRES domain range through the SIFTS segments that
    overlap it, returning a merged, sorted list of inclusive UniProt
    (start, end) ranges. Portions of a domain range with no SIFTS coverage
    are simply omitted (they have no UniProt/AlphaFold equivalent)."""
    projected = []
    for d_start, d_end in domain_ranges:
        for seg in sifts_segments:
            lo = max(d_start, seg["res_beg"])
            hi = min(d_end, seg["res_end"])
            if lo > hi:
                continue
            sp_lo = seg["sp_beg"] + (lo - seg["res_beg"])
            sp_hi = seg["sp_beg"] + (hi - seg["res_beg"])
            projected.append((sp_lo, sp_hi))
    if not projected:
        return []
    return coalesce_ranges(projected)


def find_alphafold_file(accession):
    local_name = None
    for fn in os.listdir(AF_LOCAL_DIR):
        m = AF_LOCAL_RE.match(fn)
        if m and m.group("acc") == accession:
            local_name = fn
            break
    if local_name is not None:
        return os.path.join(AF_LOCAL_DIR, local_name), "local"

    api_name = None
    for fn in os.listdir(AF_API_DIR):
        m = AF_API_RE.match(fn)
        if m and m.group("acc") == accession:
            api_name = fn
            break
    if api_name is not None:
        return os.path.join(AF_API_DIR, api_name), "api"

    return None, None


def parse_pdb_residues(path, is_gzipped):
    """Parse a single-model, single-chain AlphaFold PDB file into
    {resnum: one_letter_aa}, using CA atom records (one per residue)."""
    opener = gzip.open if is_gzipped else open
    residues = {}
    mode = "rt" if is_gzipped else "r"
    with opener(path, mode) as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            resname = line[17:20].strip()
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            aa = THREE_TO_ONE.get(resname, "X")
            residues[resseq] = aa
    return residues


_af_file_cache = {}


def get_alphafold_residues(accession):
    if accession in _af_file_cache:
        return _af_file_cache[accession]
    path, source = find_alphafold_file(accession)
    if path is None:
        _af_file_cache[accession] = (None, None)
        return None, None
    residues = parse_pdb_residues(path, is_gzipped=path.endswith(".gz"))
    _af_file_cache[accession] = (residues, source)
    return residues, source


def build_manifest():
    names = load_chain_set(CHAIN_SET_PATH)
    name_to_split = load_splits(SPLITS_PATH)
    cath_by_chain = load_cath_boundaries(CATH_BOUNDARIES_PATH)
    sifts_by_chain = load_sifts(SIFTS_PATH)

    records = []
    drop_reasons = {}

    for name in names:
        pdbid, chain = name.split(".")
        split = name_to_split.get(name)
        if split is None:
            drop_reasons[name] = "not in ProteinInvBench splits"
            continue

        domain_ranges = cath_by_chain.get((pdbid, chain))
        if not domain_ranges:
            drop_reasons[name] = "no CATH 4.2 domain"
            continue

        sifts_segments = sifts_by_chain.get((pdbid, chain))
        if not sifts_segments:
            drop_reasons[name] = "no UniProt accession (SIFTS)"
            continue

        accessions = {seg["sp_primary"] for seg in sifts_segments}
        if len(accessions) > 1:
            # Ambiguous chain -> UniProt mapping; use the accession backing
            # the most SIFTS-mapped residues.
            def acc_len(acc):
                return sum(
                    seg["res_end"] - seg["res_beg"] + 1
                    for seg in sifts_segments
                    if seg["sp_primary"] == acc
                )

            accession = max(accessions, key=acc_len)
            sifts_segments = [s for s in sifts_segments if s["sp_primary"] == accession]
        else:
            accession = next(iter(accessions))

        uniprot_ranges = project_ranges_to_uniprot(domain_ranges, sifts_segments)
        if not uniprot_ranges:
            drop_reasons[name] = "CATH domain does not project onto UniProt via SIFTS"
            continue

        residues, source = get_alphafold_residues(accession)
        if residues is None:
            drop_reasons[name] = f"no AlphaFold structure for {accession}"
            continue

        seq_parts = []
        final_ranges = []
        ok = True
        for start, end in uniprot_ranges:
            available = [r for r in range(start, end + 1) if r in residues]
            if not available:
                continue
            # Keep contiguous covered sub-segments; AlphaFold models are
            # expected to fully cover 1..length, so normally this is just
            # the original (start, end).
            seg_start = available[0]
            prev = seg_start
            for r in available[1:] + [None]:
                if r is not None and r == prev + 1:
                    prev = r
                    continue
                final_ranges.append((seg_start, prev))
                seq_parts.append("".join(residues[i] for i in range(seg_start, prev + 1)))
                if r is not None:
                    seg_start = r
                    prev = r
        if not final_ranges:
            drop_reasons[name] = f"UniProt range not covered by AlphaFold model for {accession}"
            continue

        final_ranges = coalesce_ranges(final_ranges)
        sequence = "".join(residues[i] for a, b in final_ranges for i in range(a, b + 1))

        records.append({
            "domain_id": name,
            "split": split,
            "uniprot": accession,
            "sequence": sequence,
            "ranges": [[a, b] for a, b in final_ranges],
        })

    return records, drop_reasons


def main():
    records, drop_reasons = build_manifest()

    with open(OUTPUT_PATH, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    print(f"Wrote {len(records)} records to {OUTPUT_PATH}", file=sys.stderr)
    print(f"Dropped {len(drop_reasons)} chains:", file=sys.stderr)
    for name, reason in sorted(drop_reasons.items()):
        print(f"  {name}: {reason}", file=sys.stderr)

    from collections import Counter
    split_counts = Counter(r["split"] for r in records)
    print(f"Split counts: {dict(split_counts)}", file=sys.stderr)


if __name__ == "__main__":
    main()
