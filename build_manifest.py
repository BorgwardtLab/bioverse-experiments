#!/usr/bin/env python3
"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

For every chain in the fixed 100-chain subsample under raw/, resolve its CATH
4.2 domain(s), project the SEQRES domain boundaries through SIFTS onto UniProt
residue numbers, and crop the AlphaFold Swiss-Prot v4 structure of that
UniProt accession to those ranges. Writes dataset_manifest.jsonl.
"""
import csv
import gzip
import json
import os
import sys
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "raw")

CHAIN_SET_PATH = os.path.join(RAW, "ProteinInvBench", "data", "cath4.2", "chain_set.jsonl")
SPLITS_PATH = os.path.join(RAW, "ProteinInvBench", "data", "cath4.2", "chain_set_splits.json")
SIFTS_PATH = os.path.join(RAW, "SIFTS", "pdb_chain_uniprot.csv")
CATH_BOUNDARIES_PATH = os.path.join(
    RAW, "CATH", "v4_2_0", "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
)
AF_V4_DIR = os.path.join(RAW, "AlphaFoldDB", "v4", "swissprot_pdb")
AF_API_DIR = os.path.join(RAW, "AlphaFoldDB", "api")

OUT_PATH = os.path.join(ROOT, "dataset_manifest.jsonl")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M", "UNK": "X",
}


def load_chain_set(path):
    names = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            names.append(d["name"])
    return names


def load_splits(path):
    with open(path) as f:
        d = json.load(f)
    split_of = {}
    rename = {"train": "train", "validation": "val", "test": "test"}
    for raw_split, names in d.items():
        out_split = rename.get(raw_split, raw_split)
        for n in names:
            split_of[n] = out_split
    return split_of


def load_sifts(path):
    """Return dict (pdbid, chain) -> dict accession -> list of segments.

    Each segment is (res_beg, res_end, sp_beg, sp_end) in SEQRES/UniProt
    numbering respectively.
    """
    mapping = {}
    with open(path) as f:
        lines = f.readlines()
    # First line is a comment/version header, second is the real CSV header.
    reader = csv.DictReader(lines[1:])
    for row in reader:
        pdbid = row["PDB"].strip()
        chain = row["CHAIN"].strip()
        acc = row["SP_PRIMARY"].strip()
        res_beg = row["RES_BEG"].strip()
        res_end = row["RES_END"].strip()
        sp_beg = row["SP_BEG"].strip()
        sp_end = row["SP_END"].strip()
        if not (res_beg and res_end and sp_beg and sp_end):
            continue
        res_beg, res_end, sp_beg, sp_end = int(res_beg), int(res_end), int(sp_beg), int(sp_end)
        key = (pdbid, chain)
        mapping.setdefault(key, {}).setdefault(acc, []).append((res_beg, res_end, sp_beg, sp_end))
    return mapping


def load_cath_boundaries(path):
    """Return dict domain_id (7-char CATH domain id) -> list of (start, end)."""
    domains = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            domain_id, ranges_str = parts
            segments = []
            for seg in ranges_str.split(","):
                seg = seg.strip()
                if not seg:
                    continue
                start_s, end_s = seg.split("-")
                segments.append((int(start_s), int(end_s)))
            domains[domain_id] = segments
    return domains


def find_chain_domains(cath_boundaries, pdbid, chain):
    prefix = pdbid + chain
    result = []
    for domain_id, segments in cath_boundaries.items():
        if len(domain_id) == len(prefix) + 2 and domain_id.startswith(prefix):
            result.append((domain_id, segments))
    return result


def map_seqres_to_uniprot(seqres_positions, segments):
    """Map a set of SEQRES positions through SIFTS segments to UniProt numbers."""
    mapped = set()
    for pos in seqres_positions:
        for res_beg, res_end, sp_beg, sp_end in segments:
            if res_beg <= pos <= res_end:
                mapped.add(sp_beg + (pos - res_beg))
                break
    return mapped


def contiguous_ranges(sorted_positions):
    if not sorted_positions:
        return []
    ranges = []
    start = prev = sorted_positions[0]
    for p in sorted_positions[1:]:
        if p == prev + 1:
            prev = p
            continue
        ranges.append([start, prev])
        start = prev = p
    ranges.append([start, prev])
    return ranges


def find_local_af_structure(accession):
    """Return (text_lines, source) for an AlphaFold structure already under raw/."""
    v4_path = os.path.join(AF_V4_DIR, "AF-%s-F1-model_v4.pdb.gz" % accession)
    if os.path.isfile(v4_path):
        with gzip.open(v4_path, "rt") as f:
            return f.readlines(), v4_path
    if os.path.isdir(AF_API_DIR):
        for fname in os.listdir(AF_API_DIR):
            if fname.startswith("AF-%s-F1-model_v" % accession) and fname.endswith(".pdb"):
                with open(os.path.join(AF_API_DIR, fname)) as f:
                    return f.readlines(), os.path.join(AF_API_DIR, fname)
    return None, None


def fetch_af_structure(accession):
    """Fetch an AlphaFold v4 model from the AlphaFold API. Returns lines or None."""
    url = "https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v4.pdb" % accession
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read().decode("utf-8", errors="replace")
        return data.splitlines(keepends=True), url
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        sys.stderr.write("  fetch failed for %s: %s\n" % (accession, e))
        return None, None


def parse_residues_from_pdb_lines(lines):
    """Return dict resnum (int) -> one-letter amino acid code, from CA atoms."""
    residues = {}
    for line in lines:
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        alt_loc = line[16].strip()
        if alt_loc not in ("", "A"):
            continue
        res_name = line[17:20].strip()
        try:
            res_seq = int(line[22:26])
        except ValueError:
            continue
        residues[res_seq] = AA3_TO_1.get(res_name, "X")
    return residues


def main():
    chain_names = load_chain_set(CHAIN_SET_PATH)
    split_of = load_splits(SPLITS_PATH)
    sifts = load_sifts(SIFTS_PATH)
    cath_boundaries = load_cath_boundaries(CATH_BOUNDARIES_PATH)

    af_structure_cache = {}
    records = []
    drop_reasons = {}

    for name in chain_names:
        pdbid, chain = name.split(".", 1)
        split = split_of.get(name)
        if split is None:
            drop_reasons[name] = "no split"
            continue

        chain_domains = find_chain_domains(cath_boundaries, pdbid, chain)
        if not chain_domains:
            drop_reasons[name] = "no domain"
            continue

        seqres_positions = set()
        for _domain_id, segments in chain_domains:
            for start, end in segments:
                seqres_positions.update(range(start, end + 1))

        sifts_key = (pdbid, chain)
        accession_map = sifts.get(sifts_key)
        if not accession_map:
            drop_reasons[name] = "no uniprot accession (no sifts row)"
            continue

        best_acc = None
        best_mapped = set()
        for acc, segments in accession_map.items():
            mapped = map_seqres_to_uniprot(seqres_positions, segments)
            if len(mapped) > len(best_mapped):
                best_mapped = mapped
                best_acc = acc

        if not best_acc or not best_mapped:
            drop_reasons[name] = "no uniprot accession (domain does not overlap sifts range)"
            continue

        uniprot_positions = sorted(best_mapped)
        ranges = contiguous_ranges(uniprot_positions)

        if best_acc in af_structure_cache:
            residues, source = af_structure_cache[best_acc]
        else:
            lines, source = find_local_af_structure(best_acc)
            if lines is None:
                lines, source = fetch_af_structure(best_acc)
            if lines is None:
                residues = None
            else:
                residues = parse_residues_from_pdb_lines(lines)
            af_structure_cache[best_acc] = (residues, source)

        if not residues:
            drop_reasons[name] = "no AlphaFold structure resolved for %s" % best_acc
            continue

        missing = [p for p in uniprot_positions if p not in residues]
        if missing:
            drop_reasons[name] = (
                "AlphaFold structure for %s missing %d/%d required residues"
                % (best_acc, len(missing), len(uniprot_positions))
            )
            continue

        sequence = "".join(residues[p] for p in uniprot_positions)

        records.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": best_acc,
                "sequence": sequence,
                "ranges": ranges,
            }
        )

    with open(OUT_PATH, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    sys.stderr.write("Wrote %d / %d chains to %s\n" % (len(records), len(chain_names), OUT_PATH))
    if drop_reasons:
        sys.stderr.write("Dropped %d chains:\n" % len(drop_reasons))
        for name, reason in sorted(drop_reasons.items()):
            sys.stderr.write("  %s: %s\n" % (name, reason))

    accessions_fetched_live = [
        acc for acc, (res, src) in af_structure_cache.items()
        if src and src.startswith("http")
    ]
    if accessions_fetched_live:
        sys.stderr.write(
            "Fetched %d structure(s) live from the AlphaFold API: %s\n"
            % (len(accessions_fetched_live), ", ".join(sorted(accessions_fetched_live)))
        )


if __name__ == "__main__":
    main()
