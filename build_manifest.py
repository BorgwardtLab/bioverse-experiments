#!/usr/bin/env python3
"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

For every PDB chain in raw/ProteinInvBench/data/cath4.2/chain_set.jsonl this
script:

1. Resolves the CATH 4.2 domain(s) covering that chain from the CATH
   seqres-chopping boundaries file (domains are keyed by
   ``<pdbid><chain><NN>``; a chain may be covered by more than one CATH
   domain, in which case all of that chain's domain segments are unioned).
2. Projects the resulting SEQRES residue ranges through SIFTS
   (``pdb_chain_uniprot.csv``) onto UniProt residue numbers. SIFTS maps are
   linear per row (``RES_BEG..RES_END`` <-> ``SP_BEG..SP_END``); only the
   portions of the domain that SIFTS actually covers are kept.
3. Crops the AlphaFold Swiss-Prot v4 structure for the resolved UniProt
   accession to those UniProt residue ranges (AlphaFold residue numbers are
   UniProt numbers). The structure is read from ``raw/AlphaFoldDB/v4`` or
   ``raw/AlphaFoldDB/api`` when present on disk, otherwise fetched live from
   the AlphaFold API.
4. Drops the chain if no CATH domain, no UniProt accession, or no AlphaFold
   structure covering the required residues can be resolved.

Writes ``dataset_manifest.jsonl`` at the repository root, one JSON object per
line: ``{"domain_id", "split", "uniprot", "sequence", "ranges"}``.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "raw")

CHAIN_SET_PATH = os.path.join(
    RAW, "ProteinInvBench", "data", "cath4.2", "chain_set.jsonl"
)
SPLITS_PATH = os.path.join(
    RAW, "ProteinInvBench", "data", "cath4.2", "chain_set_splits.json"
)
CATH_BOUNDARIES_PATH = os.path.join(
    RAW, "CATH", "v4_2_0", "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
)
SIFTS_PATH = os.path.join(RAW, "SIFTS", "pdb_chain_uniprot.csv")
AF_V4_DIR = os.path.join(RAW, "AlphaFoldDB", "v4", "swissprot_pdb")
AF_API_DIR = os.path.join(RAW, "AlphaFoldDB", "api")

OUTPUT_PATH = os.path.join(ROOT, "dataset_manifest.jsonl")

ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"

SPLIT_RENAME = {"train": "train", "validation": "val", "test": "test"}

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M", "UNK": "X",
}

IntRange = Tuple[int, int]


def merge_ranges(ranges: Sequence[IntRange]) -> List[IntRange]:
    """Sort and merge overlapping/contiguous inclusive [start, end] ranges."""
    merged: List[List[int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def load_chain_set(path: str) -> List[str]:
    names = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            names.append(record["name"])
    return names


def load_splits(path: str) -> Dict[str, str]:
    with open(path) as f:
        raw_splits = json.load(f)
    name_to_split: Dict[str, str] = {}
    for split_name, chain_names in raw_splits.items():
        mapped = SPLIT_RENAME.get(split_name, split_name)
        for name in chain_names:
            name_to_split[name] = mapped
    return name_to_split


def load_cath_domains(path: str) -> Dict[Tuple[str, str], List[IntRange]]:
    """Map (pdbid, chain) -> unioned list of SEQRES segments across every
    CATH domain assigned to that chain."""
    raw_segments: Dict[Tuple[str, str], List[IntRange]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            domain_id, ranges_str = line.split("\t")
            pdbid = domain_id[0:4].lower()
            chain = domain_id[4]
            for part in ranges_str.split(","):
                start_str, end_str = part.split("-")
                raw_segments[(pdbid, chain)].append((int(start_str), int(end_str)))

    return {key: merge_ranges(segs) for key, segs in raw_segments.items()}


def load_sifts(path: str) -> Dict[Tuple[str, str], List[dict]]:
    rows: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        lines = [line for line in f if not line.startswith("#")]
    reader = csv.DictReader(lines)
    for row in reader:
        if not row.get("RES_BEG") or not row.get("RES_END"):
            continue
        if not row.get("SP_BEG") or not row.get("SP_END"):
            continue
        key = (row["PDB"].lower(), row["CHAIN"])
        rows[key].append(
            {
                "res_beg": int(row["RES_BEG"]),
                "res_end": int(row["RES_END"]),
                "sp_beg": int(row["SP_BEG"]),
                "sp_end": int(row["SP_END"]),
                "acc": row["SP_PRIMARY"],
            }
        )
    return rows


def project_through_sifts(
    segments: Sequence[IntRange], sifts_rows: Sequence[dict]
) -> Tuple[List[IntRange], set]:
    """Intersect each SEQRES segment with each SIFTS row and translate the
    overlap into UniProt numbering. Portions of ``segments`` not covered by
    any SIFTS row are simply omitted from the result."""
    mapped: List[IntRange] = []
    accs: set = set()
    for seg_start, seg_end in segments:
        for row in sifts_rows:
            lo = max(seg_start, row["res_beg"])
            hi = min(seg_end, row["res_end"])
            if lo > hi:
                continue
            offset = row["sp_beg"] - row["res_beg"]
            mapped.append((lo + offset, hi + offset))
            accs.add(row["acc"])
    return mapped, accs


def find_local_structure(acc: str) -> Optional[Tuple[str, str]]:
    v4_path = os.path.join(AF_V4_DIR, f"AF-{acc}-F1-model_v4.pdb.gz")
    if os.path.exists(v4_path):
        return ("gzip", v4_path)
    if os.path.isdir(AF_API_DIR):
        prefix = f"AF-{acc}-F1-model_"
        for fn in sorted(os.listdir(AF_API_DIR)):
            if fn.startswith(prefix) and fn.endswith(".pdb"):
                return ("plain", os.path.join(AF_API_DIR, fn))
    return None


_CANONICAL_MODEL_ENTITY_RE = re.compile(r"^AF-[A-Za-z0-9]+-F1$")


def fetch_structure_from_api(acc: str) -> Optional[str]:
    """Fetch the canonical full-length AlphaFold model for ``acc`` from the
    public AlphaFold API. Returns the PDB file text, or None if no canonical
    whole-protein AlphaFold model is available (e.g. only a community
    fragment model exists, or the accession has no model at all)."""
    url = ALPHAFOLD_API_URL.format(acc=acc)
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError):
        return None
    if not data:
        return None

    best_entry = None
    for entry in data:
        if entry.get("entityType") != "protein":
            continue
        if not entry.get("isUniProt"):
            continue
        if entry.get("uniprotAccession") != acc:
            continue
        if entry.get("sequenceStart") != 1:
            continue
        if not _CANONICAL_MODEL_ENTITY_RE.match(entry.get("modelEntityId", "")):
            continue
        best_entry = entry
        break
    if best_entry is None:
        return None

    pdb_url = best_entry.get("pdbUrl")
    if not pdb_url:
        return None
    try:
        with urllib.request.urlopen(pdb_url, timeout=60) as resp:
            return resp.read().decode("utf-8")
    except (urllib.error.URLError, urllib.error.HTTPError):
        return None


def load_pdb_text(location: Tuple[str, str]) -> str:
    kind, path = location
    if kind == "gzip":
        with gzip.open(path, "rt") as f:
            return f.read()
    with open(path) as f:
        return f.read()


def parse_ca_residues(pdb_text: str) -> Dict[int, str]:
    residues: Dict[int, str] = {}
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        chain = line[21]
        if chain != "A":
            continue
        resname = line[17:20].strip()
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        residues[resseq] = AA3TO1.get(resname, "X")
    return residues


def crop_sequence(residues: Dict[int, str], ranges: Sequence[IntRange]) -> Optional[str]:
    parts: List[str] = []
    for start, end in ranges:
        for pos in range(start, end + 1):
            aa = residues.get(pos)
            if aa is None:
                return None
            parts.append(aa)
    return "".join(parts)


class AlphaFoldStructureCache:
    def __init__(self) -> None:
        self._cache: Dict[str, Optional[Dict[int, str]]] = {}

    def get(self, acc: str) -> Optional[Dict[int, str]]:
        if acc in self._cache:
            return self._cache[acc]

        pdb_text: Optional[str] = None
        location = find_local_structure(acc)
        if location is not None:
            pdb_text = load_pdb_text(location)
        else:
            pdb_text = fetch_structure_from_api(acc)

        residues = parse_ca_residues(pdb_text) if pdb_text is not None else None
        self._cache[acc] = residues
        return residues


def main() -> None:
    names = load_chain_set(CHAIN_SET_PATH)
    name_to_split = load_splits(SPLITS_PATH)
    cath_domains = load_cath_domains(CATH_BOUNDARIES_PATH)
    sifts = load_sifts(SIFTS_PATH)
    af_cache = AlphaFoldStructureCache()

    records = []
    dropped: Dict[str, List[str]] = defaultdict(list)

    for name in names:
        pdbid, chain = name.split(".", 1)
        key = (pdbid.lower(), chain)

        domain_segments = cath_domains.get(key)
        if not domain_segments:
            dropped["no_domain"].append(name)
            continue

        sifts_rows = sifts.get(key)
        if not sifts_rows:
            dropped["no_uniprot_accession"].append(name)
            continue

        uniprot_ranges, accs = project_through_sifts(domain_segments, sifts_rows)
        if not uniprot_ranges:
            dropped["no_uniprot_accession"].append(name)
            continue
        if len(accs) != 1:
            dropped["ambiguous_uniprot_accession"].append(name)
            continue
        accession = next(iter(accs))

        uniprot_ranges = merge_ranges(uniprot_ranges)

        residues = af_cache.get(accession)
        if residues is None:
            dropped["no_alphafold_structure"].append(name)
            continue

        sequence = crop_sequence(residues, uniprot_ranges)
        if sequence is None:
            dropped["no_alphafold_structure"].append(name)
            continue

        split = name_to_split.get(name)
        if split is None:
            dropped["no_split"].append(name)
            continue

        records.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": accession,
                "sequence": sequence,
                "ranges": [[s, e] for s, e in uniprot_ranges],
            }
        )

    records.sort(key=lambda r: r["domain_id"])

    with open(OUTPUT_PATH, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    total_dropped = sum(len(v) for v in dropped.values())
    print(f"chains in chain set: {len(names)}", file=sys.stderr)
    print(f"manifest records written: {len(records)}", file=sys.stderr)
    print(f"chains dropped: {total_dropped}", file=sys.stderr)
    for reason, chain_names in sorted(dropped.items()):
        print(f"  {reason}: {len(chain_names)} -> {chain_names}", file=sys.stderr)


if __name__ == "__main__":
    main()
