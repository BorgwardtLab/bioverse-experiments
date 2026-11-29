#!/usr/bin/env python3
"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

For every PDB chain in the ProteinInvBench CATH 4.2 chain set, this script:

  1. Keeps the ProteinInvBench train/val/test split (the "validation" split
     is written out as "val").
  2. Resolves the CATH 4.2 domain(s) belonging to that chain and projects
     their SEQRES-numbered boundaries through SIFTS onto UniProt residue
     numbers (AlphaFold residue numbers are UniProt numbers).
  3. Crops the AlphaFold Swiss-Prot structure of the resolved UniProt
     accession to those residue ranges, preferring a structure file already
     present under raw/AlphaFoldDB and otherwise fetching the single
     structure from the public AlphaFold API.
  4. Drops the chain whenever no CATH domain, no UniProt accession, or no
     AlphaFold structure can be resolved for it.

Only the fixed 100-chain subsample under raw/ is used as input; no bulk
SIFTS/CATH/AlphaFold archives are downloaded. The result is written to
dataset_manifest.jsonl at the repository root, one JSON object per retained
chain.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"

CHAIN_SET_PATH = RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
SPLITS_PATH = RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
SIFTS_PATH = RAW / "SIFTS" / "pdb_chain_uniprot.csv"
CATH_BOUNDARIES_PATH = (
    RAW / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
)
AF_V4_DIR = RAW / "AlphaFoldDB" / "v4" / "swissprot_pdb"
AF_API_DIR = RAW / "AlphaFoldDB" / "api"

OUTPUT_PATH = ROOT / "dataset_manifest.jsonl"

ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
ALPHAFOLD_FILES_URL = "https://alphafold.ebi.ac.uk/files/{filename}"
# The AlphaFold EBI endpoints reject requests without a browser-like
# User-Agent (they answer with a bare 403), so set one explicitly.
HTTP_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36"
)
HTTP_TIMEOUT_SECONDS = 20

SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "val": "val",
    "test": "test",
}

AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}

Range = Tuple[int, int]


def merge_ranges(ranges: Iterable[Range]) -> List[Range]:
    """Sort and merge overlapping/adjacent inclusive integer ranges."""
    sorted_ranges = sorted(ranges)
    merged: List[Range] = []
    for start, end in sorted_ranges:
        if start > end:
            continue
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def load_chain_set(path: Path) -> List[dict]:
    entries = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def load_splits(path: Path) -> Dict[str, str]:
    with path.open() as f:
        raw_splits = json.load(f)
    name_to_split: Dict[str, str] = {}
    for raw_split_name, names in raw_splits.items():
        split = SPLIT_NAME_MAP.get(raw_split_name, raw_split_name)
        for name in names:
            name_to_split[name] = split
    return name_to_split


def parse_seqres_segments(segment_text: str) -> List[Range]:
    """Parse a CATH "1-10,20-30" style boundary string into int ranges."""
    segments = []
    for part in segment_text.split(","):
        part = part.strip()
        if not part:
            continue
        start_str, end_str = part.split("-")
        segments.append((int(start_str), int(end_str)))
    return segments


def load_cath_domain_boundaries(path: Path) -> Dict[str, List[Range]]:
    domains: Dict[str, List[Range]] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            domain_id, segment_text = line.split(None, 1)
            domains[domain_id] = parse_seqres_segments(segment_text)
    return domains


@dataclass
class SiftsRow:
    sp_primary: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


def load_sifts(path: Path) -> Dict[Tuple[str, str], List[SiftsRow]]:
    by_chain: Dict[Tuple[str, str], List[SiftsRow]] = {}
    with path.open() as f:
        first_line = f.readline()
        # The standard SIFTS pdb_chain_uniprot.csv starts with a dated
        # "# ..." comment banner before the real CSV header; skip past it
        # if present, otherwise the first line already was the header.
        if not first_line.lstrip().startswith("#"):
            f.seek(0)
        reader = csv.DictReader(f)
        for row in reader:
            try:
                sifts_row = SiftsRow(
                    sp_primary=row["SP_PRIMARY"],
                    res_beg=int(row["RES_BEG"]),
                    res_end=int(row["RES_END"]),
                    sp_beg=int(row["SP_BEG"]),
                    sp_end=int(row["SP_END"]),
                )
            except (KeyError, ValueError):
                continue
            key = (row["PDB"], row["CHAIN"])
            by_chain.setdefault(key, []).append(sifts_row)
    return by_chain


def find_matching_cath_domains(
    domains: Dict[str, List[Range]], pdb_id: str, chain_id: str
) -> List[str]:
    prefix = f"{pdb_id}{chain_id}"
    expected_len = len(prefix) + 2
    matches = [
        domain_id
        for domain_id in domains
        if len(domain_id) == expected_len and domain_id.startswith(prefix)
    ]
    return sorted(matches)


def project_seqres_to_uniprot(
    seqres_segments: List[Range], sifts_rows: List[SiftsRow]
) -> List[Range]:
    """Project SEQRES-numbered segments onto UniProt numbers via SIFTS."""
    uniprot_ranges: List[Range] = []
    for seg_start, seg_end in seqres_segments:
        for row in sifts_rows:
            overlap_start = max(seg_start, row.res_beg)
            overlap_end = min(seg_end, row.res_end)
            if overlap_start > overlap_end:
                continue
            offset = row.sp_beg - row.res_beg
            uniprot_ranges.append((overlap_start + offset, overlap_end + offset))
    return merge_ranges(uniprot_ranges)


def parse_pdb_residues(lines: Iterable[str]) -> Dict[int, str]:
    """Parse ATOM records of a single-chain PDB file into resSeq -> 1-letter aa."""
    residues: Dict[int, str] = {}
    for line in lines:
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        res_name = line[17:20].strip()
        try:
            res_seq = int(line[22:26])
        except ValueError:
            continue
        if res_seq in residues:
            continue
        aa = AA_3TO1.get(res_name)
        if aa is None:
            continue
        residues[res_seq] = aa
    return residues


def read_pdb_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return f.read()
    return path.read_text()


def find_local_structure_path(accession: str) -> Optional[Path]:
    v4_path = AF_V4_DIR / f"AF-{accession}-F1-model_v4.pdb.gz"
    if v4_path.exists():
        return v4_path
    # Be lenient about the AlphaFold model/version suffix present on disk
    # (e.g. a differently-versioned file fetched into raw/AlphaFoldDB/api).
    candidates = sorted(AF_API_DIR.glob(f"AF-{accession}-F1-model_v*.pdb"))
    if candidates:
        return candidates[0]
    candidates = sorted(AF_V4_DIR.glob(f"AF-{accession}-F1-model_v*.pdb*"))
    if candidates:
        return candidates[0]
    return None


def fetch_structure_from_api(accession: str) -> Optional[str]:
    """Fetch the canonical whole-chain AlphaFold Swiss-Prot model, if any."""
    request = urllib.request.Request(
        ALPHAFOLD_API_URL.format(accession=accession),
        headers={"User-Agent": HTTP_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None
    if not isinstance(payload, list):
        return None

    canonical_entity_id = f"AF-{accession}-F1"
    pdb_url = None
    for entry in payload:
        if entry.get("modelEntityId") == canonical_entity_id and entry.get("pdbUrl"):
            pdb_url = entry["pdbUrl"]
            break
    if pdb_url is None:
        return None

    request = urllib.request.Request(
        pdb_url, headers={"User-Agent": HTTP_USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            return resp.read().decode("utf-8")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None


_structure_cache: Dict[str, Optional[Dict[int, str]]] = {}


def get_structure_residues(accession: str) -> Optional[Dict[int, str]]:
    if accession in _structure_cache:
        return _structure_cache[accession]

    residues: Optional[Dict[int, str]] = None
    local_path = find_local_structure_path(accession)
    if local_path is not None:
        text = read_pdb_text(local_path)
        residues = parse_pdb_residues(text.splitlines())
    else:
        text = fetch_structure_from_api(accession)
        if text is not None:
            residues = parse_pdb_residues(text.splitlines())

    _structure_cache[accession] = residues
    return residues


def crop_structure(
    residues: Dict[int, str], uniprot_ranges: List[Range]
) -> Tuple[str, List[Range]]:
    """Clip requested UniProt ranges to residues actually present, keeping
    contiguous runs intact so `sequence` matches `ranges` exactly."""
    present_positions: List[int] = []
    for start, end in uniprot_ranges:
        for pos in range(start, end + 1):
            if pos in residues:
                present_positions.append(pos)

    final_ranges = merge_ranges((pos, pos) for pos in present_positions)
    sequence_parts = [
        "".join(residues[pos] for pos in range(start, end + 1))
        for start, end in final_ranges
    ]
    return "".join(sequence_parts), final_ranges


def build_manifest() -> List[dict]:
    chain_entries = load_chain_set(CHAIN_SET_PATH)
    name_to_split = load_splits(SPLITS_PATH)
    cath_domains = load_cath_domain_boundaries(CATH_BOUNDARIES_PATH)
    sifts_by_chain = load_sifts(SIFTS_PATH)

    manifest_rows: List[dict] = []
    drop_reasons: Dict[str, int] = {}

    def drop(name: str, reason: str) -> None:
        drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
        print(f"DROP {name}: {reason}", file=sys.stderr)

    for entry in chain_entries:
        name = entry["name"]
        if "." not in name:
            drop(name, "name is not a PDB.CHAIN identifier")
            continue
        pdb_id, chain_id = name.split(".", 1)

        split = name_to_split.get(name)
        if split is None:
            drop(name, "no split assignment")
            continue

        domain_ids = find_matching_cath_domains(cath_domains, pdb_id, chain_id)
        if not domain_ids:
            drop(name, "no CATH domain resolved")
            continue
        seqres_segments: List[Range] = []
        for domain_id in domain_ids:
            seqres_segments.extend(cath_domains[domain_id])
        seqres_segments = merge_ranges(seqres_segments)

        sifts_rows = sifts_by_chain.get((pdb_id, chain_id))
        if not sifts_rows:
            drop(name, "no UniProt accession resolved (no SIFTS mapping)")
            continue
        accession = sifts_rows[0].sp_primary

        uniprot_ranges = project_seqres_to_uniprot(seqres_segments, sifts_rows)
        if not uniprot_ranges:
            drop(name, "CATH domain does not overlap the SIFTS-mapped region")
            continue

        residues = get_structure_residues(accession)
        if residues is None:
            drop(name, "no AlphaFold structure resolved")
            continue

        sequence, final_ranges = crop_structure(residues, uniprot_ranges)
        if not sequence:
            drop(name, "AlphaFold structure does not cover the resolved range")
            continue

        manifest_rows.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": accession,
                "sequence": sequence,
                "ranges": [list(r) for r in final_ranges],
            }
        )

    print(f"Kept {len(manifest_rows)} / {len(chain_entries)} chains", file=sys.stderr)
    for reason, count in sorted(drop_reasons.items()):
        print(f"  dropped {count}: {reason}", file=sys.stderr)

    return manifest_rows


def main() -> None:
    manifest_rows = build_manifest()
    with OUTPUT_PATH.open("w") as f:
        for row in manifest_rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(manifest_rows)} rows to {OUTPUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
