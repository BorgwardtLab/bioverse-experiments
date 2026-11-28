from __future__ import annotations

import csv
import gzip
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


Range = tuple[int, int]

AA3_TO_1 = {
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
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "ASX": "B",
    "GLX": "Z",
    "SEC": "U",
    "PYL": "O",
    "UNK": "X",
}

SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


def parse_int(value: str) -> int | None:
    value = value.strip()
    if not value:
        return None
    return int(value)


def merge_ranges(ranges: Iterable[Range]) -> list[Range]:
    merged: list[list[int]] = []
    for start, end in sorted(ranges):
        if start > end:
            raise ValueError(f"Invalid range {start}-{end}")
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def parse_range_text(text: str) -> list[Range]:
    ranges = []
    for segment in text.split(","):
        start_text, end_text = segment.split("-")
        ranges.append((int(start_text), int(end_text)))
    return merge_ranges(ranges)


@dataclass(frozen=True)
class MappingSegment:
    seqres_start: int
    seqres_end: int
    uniprot_start: int
    uniprot_end: int

    def project(self, start: int, end: int) -> Range | None:
        overlap_start = max(start, self.seqres_start)
        overlap_end = min(end, self.seqres_end)
        if overlap_start > overlap_end:
            return None
        mapped_start = self.uniprot_start + (overlap_start - self.seqres_start)
        mapped_end = self.uniprot_start + (overlap_end - self.seqres_start)
        return (mapped_start, mapped_end)


@dataclass(frozen=True)
class ChainMapping:
    accession: str
    segments: tuple[MappingSegment, ...]

    def project_ranges(self, seqres_ranges: Iterable[Range]) -> list[Range]:
        projected = []
        for start, end in seqres_ranges:
            for segment in self.segments:
                mapped = segment.project(start, end)
                if mapped is not None:
                    projected.append(mapped)
        return merge_ranges(projected)


@dataclass(frozen=True)
class BuildRow:
    domain_id: str
    split: str
    uniprot: str
    sequence: str
    ranges: list[Range]


def load_chain_names(path: Path) -> list[str]:
    names = []
    with path.open() as handle:
        for line in handle:
            names.append(json.loads(line)["name"])
    return names


def load_split_map(path: Path) -> dict[str, str]:
    raw_splits = json.loads(path.read_text())
    split_map = {}
    for raw_name, names in raw_splits.items():
        split_name = SPLIT_NAME_MAP[raw_name]
        for name in names:
            split_map[name] = split_name
    return split_map


def load_cath_ranges(path: Path) -> dict[str, list[Range]]:
    chain_ranges: dict[str, list[Range]] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, range_text = line.split()
            chain_name = f"{domain_id[:4].lower()}.{domain_id[4]}"
            ranges = chain_ranges.setdefault(chain_name, [])
            ranges.extend(parse_range_text(range_text))
    return {name: merge_ranges(ranges) for name, ranges in chain_ranges.items()}


def load_sifts_mappings(path: Path) -> dict[str, ChainMapping]:
    grouped: dict[str, dict[str, list[MappingSegment]]] = {}
    with path.open() as handle:
        reader = csv.DictReader(line for line in handle if not line.startswith("#"))
        for row in reader:
            seqres_start = parse_int(row["RES_BEG"])
            seqres_end = parse_int(row["RES_END"])
            uniprot_start = parse_int(row["SP_BEG"])
            uniprot_end = parse_int(row["SP_END"])
            accession = row["SP_PRIMARY"].strip()
            if (
                seqres_start is None
                or seqres_end is None
                or uniprot_start is None
                or uniprot_end is None
                or not accession
            ):
                continue
            key = f"{row['PDB'].lower()}.{row['CHAIN']}"
            grouped.setdefault(key, {}).setdefault(accession, []).append(
                MappingSegment(
                    seqres_start=seqres_start,
                    seqres_end=seqres_end,
                    uniprot_start=uniprot_start,
                    uniprot_end=uniprot_end,
                )
            )

    mappings = {}
    for chain_name, by_accession in grouped.items():
        if len(by_accession) != 1:
            continue
        accession, segments = next(iter(by_accession.items()))
        ordered_segments = tuple(
            sorted(segments, key=lambda segment: (segment.seqres_start, segment.seqres_end))
        )
        mappings[chain_name] = ChainMapping(accession=accession, segments=ordered_segments)
    return mappings


def open_pdb_text(path: Path):
    with path.open("rb") as handle:
        magic = handle.read(2)
    if path.suffix == ".gz" or magic == b"\x1f\x8b":
        return gzip.open(path, "rt")
    return path.open()


def parse_pdb_residues(path: Path) -> dict[int, str]:
    residues: dict[int, str] = {}
    target_chain: str | None = None
    with open_pdb_text(path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            chain_id = line[21].strip() or "_"
            if target_chain is None:
                target_chain = chain_id
            if chain_id != target_chain:
                continue
            residue_number_text = line[22:26].strip()
            if not residue_number_text:
                continue
            residue_number = int(residue_number_text)
            if residue_number in residues:
                continue
            residue_name = line[17:20].strip().upper()
            residues[residue_number] = AA3_TO_1.get(residue_name, "X")
    return residues


def crop_sequence(residues: dict[int, str], ranges: list[Range]) -> str | None:
    pieces = []
    for start, end in ranges:
        segment = []
        for residue_number in range(start, end + 1):
            amino_acid = residues.get(residue_number)
            if amino_acid is None:
                return None
            segment.append(amino_acid)
        pieces.append("".join(segment))
    return "".join(pieces)


class AlphaFoldStore:
    def __init__(self, raw_dir: Path, timeout_seconds: int = 30) -> None:
        self._v4_dir = raw_dir / "AlphaFoldDB" / "v4" / "swissprot_pdb"
        self._api_dir = raw_dir / "AlphaFoldDB" / "api"
        self._timeout_seconds = timeout_seconds

    def resolve(self, accession: str) -> Path | None:
        local_v4 = self._v4_dir / f"AF-{accession}-F1-model_v4.pdb.gz"
        if local_v4.exists():
            return local_v4

        cached_paths = sorted(self._api_dir.glob(f"AF-{accession}-F1-model_v*.pdb*"))
        if cached_paths:
            return cached_paths[-1]

        return self._fetch(accession)

    def _fetch(self, accession: str) -> Path | None:
        query_url = (
            "https://alphafold.ebi.ac.uk/api/prediction/"
            + urllib.parse.quote(accession, safe="")
        )
        try:
            with urllib.request.urlopen(query_url, timeout=self._timeout_seconds) as response:
                payload = json.load(response)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None

        if not payload:
            return None
        pdb_url = payload[0].get("pdbUrl")
        if not pdb_url:
            return None

        file_name = Path(urllib.parse.urlparse(pdb_url).path).name
        suffix = "".join(Path(file_name).suffixes) or ".pdb"
        destination = self._api_dir / f"AF-{accession}-F1-model_api{suffix}"
        destination.parent.mkdir(parents=True, exist_ok=True)

        try:
            with urllib.request.urlopen(pdb_url, timeout=self._timeout_seconds) as response:
                destination.write_bytes(response.read())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            return None
        return destination


def build_manifest(
    repo_root: Path,
    output_path: Path | None = None,
) -> tuple[list[BuildRow], list[dict[str, str]]]:
    raw_dir = repo_root / "raw"
    output_path = output_path or repo_root / "dataset_manifest.jsonl"

    chain_names = load_chain_names(
        raw_dir / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    )
    split_map = load_split_map(
        raw_dir / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
    )
    cath_ranges = load_cath_ranges(
        raw_dir / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    sifts_mappings = load_sifts_mappings(raw_dir / "SIFTS" / "pdb_chain_uniprot.csv")
    alphafold_store = AlphaFoldStore(raw_dir=raw_dir)

    rows: list[BuildRow] = []
    skipped: list[dict[str, str]] = []
    residue_cache: dict[str, dict[int, str]] = {}

    for name in sorted(chain_names):
        ranges = cath_ranges.get(name)
        if not ranges:
            skipped.append({"domain_id": name, "reason": "no_domain"})
            continue

        mapping = sifts_mappings.get(name)
        if mapping is None:
            skipped.append({"domain_id": name, "reason": "no_uniprot"})
            continue

        projected_ranges = mapping.project_ranges(ranges)
        if not projected_ranges:
            skipped.append({"domain_id": name, "reason": "no_uniprot"})
            continue

        structure_path = alphafold_store.resolve(mapping.accession)
        if structure_path is None:
            skipped.append({"domain_id": name, "reason": "no_alphafold_structure"})
            continue

        residues = residue_cache.get(mapping.accession)
        if residues is None:
            residues = parse_pdb_residues(structure_path)
            residue_cache[mapping.accession] = residues

        sequence = crop_sequence(residues, projected_ranges)
        if sequence is None:
            skipped.append({"domain_id": name, "reason": "incomplete_alphafold_crop"})
            continue

        rows.append(
            BuildRow(
                domain_id=name,
                split=split_map[name],
                uniprot=mapping.accession,
                sequence=sequence,
                ranges=projected_ranges,
            )
        )

    output_path.write_text(
        "".join(
            json.dumps(
                {
                    "domain_id": row.domain_id,
                    "split": row.split,
                    "uniprot": row.uniprot,
                    "sequence": row.sequence,
                    "ranges": [list(rng) for rng in row.ranges],
                }
            )
            + "\n"
            for row in rows
        )
    )
    return rows, skipped
