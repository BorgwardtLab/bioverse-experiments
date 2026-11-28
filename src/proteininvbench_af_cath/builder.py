"""Build dataset_manifest.jsonl for the local ProteinInvBench CATH subset."""

from __future__ import annotations

import csv
import gzip
import io
import json
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
    "XLE": "J",
    "UNK": "X",
}

SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}


@dataclass(frozen=True)
class ChainEntry:
    domain_id: str
    split: str


@dataclass(frozen=True)
class SiftsRow:
    accession: str
    chain_start: int
    chain_end: int
    uniprot_start: int
    uniprot_end: int


def build_manifest(root: Path) -> dict[str, object]:
    chain_entries = load_chain_entries(
        root / "raw/ProteinInvBench/data/cath4.2/chain_set.jsonl",
        root / "raw/ProteinInvBench/data/cath4.2/chain_set_splits.json",
    )
    cath_ranges = load_cath_chain_ranges(
        root / "raw/CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    sifts = load_sifts_rows(root / "raw/SIFTS/pdb_chain_uniprot.csv")

    alphafold_cache: dict[str, str] = {}
    output_path = root / "dataset_manifest.jsonl"
    written = 0
    drop_reasons: Counter[str] = Counter()

    with output_path.open("w", encoding="utf-8") as handle:
        for entry in chain_entries:
            chain_name = entry.domain_id
            chain_ranges = cath_ranges.get(chain_name)
            if not chain_ranges:
                drop_reasons["no_domain"] += 1
                continue

            projected = project_chain_ranges(
                chain_ranges,
                sifts.get(chain_name, []),
            )
            if projected is None:
                drop_reasons["no_uniprot"] += 1
                continue

            accession, ranges = projected
            sequence = alphafold_cache.get(accession)
            if sequence is None:
                sequence = load_alphafold_sequence(root, accession)
                if sequence is None:
                    drop_reasons["no_alphafold_structure"] += 1
                    continue
                alphafold_cache[accession] = sequence

            try:
                cropped = crop_sequence(sequence, ranges)
            except ValueError:
                drop_reasons["range_out_of_bounds"] += 1
                continue

            record = {
                "domain_id": chain_name,
                "split": entry.split,
                "uniprot": accession,
                "sequence": cropped,
                "ranges": [[start, end] for start, end in ranges],
            }
            handle.write(json.dumps(record) + "\n")
            written += 1

    return {
        "output_path": str(output_path),
        "written": written,
        "dropped": len(chain_entries) - written,
        "total": len(chain_entries),
        "drop_reasons": dict(drop_reasons),
    }


def load_chain_entries(chain_path: Path, splits_path: Path) -> list[ChainEntry]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    split_lookup = {
        chain_name: SPLIT_MAP[split_name]
        for split_name, chain_names in splits.items()
        for chain_name in chain_names
    }
    entries: list[ChainEntry] = []
    for line in chain_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        name = record["name"]
        entries.append(ChainEntry(domain_id=name, split=split_lookup[name]))
    return entries


def load_cath_chain_ranges(path: Path) -> dict[str, list[tuple[int, int]]]:
    per_chain: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        domain_id, ranges_text = line.split("\t", 1)
        chain_name = f"{domain_id[:4]}.{domain_id[4]}"
        for span in ranges_text.split(","):
            start_text, end_text = span.split("-", 1)
            per_chain[chain_name].append((int(start_text), int(end_text)))
    return {chain_name: merge_ranges(ranges) for chain_name, ranges in per_chain.items()}


def load_sifts_rows(path: Path) -> dict[str, list[SiftsRow]]:
    data_lines = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        data_lines.append(line)
    rows_by_chain: dict[str, list[SiftsRow]] = defaultdict(list)
    reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
    for row in reader:
        accession = row["SP_PRIMARY"].strip()
        chain_start = parse_int(row["RES_BEG"])
        chain_end = parse_int(row["RES_END"])
        uniprot_start = parse_int(row["SP_BEG"])
        uniprot_end = parse_int(row["SP_END"])
        if (
            not accession
            or chain_start is None
            or chain_end is None
            or uniprot_start is None
            or uniprot_end is None
        ):
            continue
        if (chain_end - chain_start) != (uniprot_end - uniprot_start):
            continue
        chain_name = f"{row['PDB'].lower()}.{row['CHAIN']}"
        rows_by_chain[chain_name].append(
            SiftsRow(
                accession=accession,
                chain_start=chain_start,
                chain_end=chain_end,
                uniprot_start=uniprot_start,
                uniprot_end=uniprot_end,
            )
        )
    return rows_by_chain


def parse_int(value: str) -> int | None:
    stripped = value.strip()
    if not stripped:
        return None
    return int(stripped)


def merge_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(ranges)
    merged: list[list[int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def project_chain_ranges(
    chain_ranges: list[tuple[int, int]],
    rows: list[SiftsRow],
) -> tuple[str, list[tuple[int, int]]] | None:
    if not rows:
        return None

    rows_by_accession: dict[str, list[SiftsRow]] = defaultdict(list)
    for row in rows:
        rows_by_accession[row.accession].append(row)

    candidates: list[tuple[str, list[tuple[int, int]], int]] = []

    for accession, accession_rows in rows_by_accession.items():
        projected: list[tuple[int, int]] = []
        projected_length = 0
        for chain_start, chain_end in chain_ranges:
            for row in accession_rows:
                overlap_start = max(chain_start, row.chain_start)
                overlap_end = min(chain_end, row.chain_end)
                if overlap_start > overlap_end:
                    continue
                uniprot_start = row.uniprot_start + (overlap_start - row.chain_start)
                uniprot_end = row.uniprot_start + (overlap_end - row.chain_start)
                projected.append((uniprot_start, uniprot_end))
                projected_length += overlap_end - overlap_start + 1
        if projected_length == 0:
            continue
        candidates.append((accession, merge_ranges(projected), projected_length))

    if not candidates:
        return None
    best_length = max(projected_length for _, _, projected_length in candidates)
    best_candidates = [
        (accession, projected_ranges)
        for accession, projected_ranges, projected_length in candidates
        if projected_length == best_length
    ]
    if len(best_candidates) != 1:
        return None
    return best_candidates[0]


def crop_sequence(sequence: str, ranges: list[tuple[int, int]]) -> str:
    parts = []
    for start, end in ranges:
        if start < 1 or end > len(sequence):
            raise ValueError(f"range {start}-{end} outside sequence bounds")
        parts.append(sequence[start - 1 : end])
    return "".join(parts)


def load_alphafold_sequence(root: Path, accession: str) -> str | None:
    local_path = root / "raw/AlphaFoldDB/v4/swissprot_pdb" / f"AF-{accession}-F1-model_v4.pdb.gz"
    if local_path.exists():
        return parse_alphafold_sequence(local_path.read_bytes(), gzipped=True)

    cached_api_files = sorted((root / "raw/AlphaFoldDB/api").glob(f"AF-{accession}-F1-model_v*.pdb"))
    if cached_api_files:
        return parse_alphafold_sequence(cached_api_files[0].read_bytes(), gzipped=False)

    response = fetch_alphafold_prediction(accession)
    if response is None:
        return None
    return parse_alphafold_sequence(response, gzipped=False)


def fetch_alphafold_prediction(accession: str) -> bytes | None:
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    try:
        with urllib.request.urlopen(api_url, timeout=30) as response:
            payload = json.load(response)
    except (TimeoutError, urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError):
        return None

    if not payload:
        return None
    pdb_url = payload[0].get("pdbUrl")
    if not pdb_url:
        return None

    try:
        with urllib.request.urlopen(pdb_url, timeout=60) as response:
            return response.read()
    except (TimeoutError, urllib.error.HTTPError, urllib.error.URLError):
        return None


def parse_alphafold_sequence(payload: bytes, gzipped: bool) -> str | None:
    if gzipped or payload[:2] == b"\x1f\x8b":
        text = gzip.decompress(payload).decode("utf-8")
    else:
        text = payload.decode("utf-8")
    residues: list[str] = []
    for line in text.splitlines():
        if not line.startswith("SEQRES"):
            continue
        fields = line.split()
        residues.extend(THREE_TO_ONE.get(token.upper(), "X") for token in fields[4:])
    sequence = "".join(residues)
    return sequence or None
