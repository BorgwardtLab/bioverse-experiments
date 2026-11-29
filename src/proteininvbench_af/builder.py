from __future__ import annotations

import csv
import gzip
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


class AlphaFoldResolutionError(RuntimeError):
    """Raised when an AlphaFold structure cannot be resolved."""


@dataclass(frozen=True)
class SiftsMapping:
    uniprot: str
    seqres_start: int
    seqres_end: int
    uniprot_start: int
    uniprot_end: int

    def project(self, ranges: Iterable[tuple[int, int]]) -> list[list[int]]:
        projected: list[tuple[int, int]] = []
        shift = self.uniprot_start - self.seqres_start
        for start, end in ranges:
            overlap_start = max(start, self.seqres_start)
            overlap_end = min(end, self.seqres_end)
            if overlap_start > overlap_end:
                continue
            projected.append((overlap_start + shift, overlap_end + shift))
        return [[start, end] for start, end in merge_ranges(projected)]


@dataclass(frozen=True)
class AlphaFoldStructure:
    accession: str
    sequence: str
    residue_start: int
    residue_end: int
    source: str

    def crop(self, ranges: Iterable[tuple[int, int] | list[int]]) -> str:
        pieces: list[str] = []
        for start, end in ranges:
            if start < self.residue_start or end > self.residue_end:
                raise AlphaFoldResolutionError(
                    f"{self.accession}: range {start}-{end} falls outside "
                    f"available residues {self.residue_start}-{self.residue_end}"
                )
            left = start - self.residue_start
            right = end - self.residue_start + 1
            pieces.append(self.sequence[left:right])
        return "".join(pieces)


@dataclass(frozen=True)
class ManifestRow:
    domain_id: str
    split: str
    uniprot: str
    sequence: str
    ranges: list[list[int]]


@dataclass(frozen=True)
class BuildResult:
    rows: list[ManifestRow]
    dropped: dict[str, str]
    source_counts: Counter


def build_manifest(repo_root: Path) -> BuildResult:
    repo_root = repo_root.resolve()
    raw_root = repo_root / "raw"
    chain_entries = load_chain_entries(raw_root)
    split_by_name = load_splits(raw_root)
    cath_ranges_by_chain = load_cath_ranges(raw_root)
    sifts_by_chain = load_sifts(raw_root)

    structure_cache: dict[str, AlphaFoldStructure] = {}
    rows: list[ManifestRow] = []
    dropped: dict[str, str] = {}
    source_counts: Counter = Counter()

    for entry in chain_entries:
        domain_id = entry["name"]
        split = split_by_name[domain_id]
        cath_ranges = cath_ranges_by_chain.get(domain_id)
        if not cath_ranges:
            dropped[domain_id] = "no_domain"
            continue

        sifts = sifts_by_chain.get(domain_id)
        if sifts is None:
            dropped[domain_id] = "no_uniprot"
            continue

        projected_ranges = sifts.project(cath_ranges)
        if not projected_ranges:
            dropped[domain_id] = "no_projected_range"
            continue

        structure = structure_cache.get(sifts.uniprot)
        if structure is None:
            structure = resolve_alphafold_structure(raw_root, sifts.uniprot)
            if structure is None:
                dropped[domain_id] = "no_alphafold_structure"
                continue
            structure_cache[sifts.uniprot] = structure

        try:
            sequence = structure.crop(projected_ranges)
        except AlphaFoldResolutionError:
            dropped[domain_id] = "alphafold_range_mismatch"
            continue

        source_counts[structure.source] += 1
        rows.append(
            ManifestRow(
                domain_id=domain_id,
                split=split,
                uniprot=sifts.uniprot,
                sequence=sequence,
                ranges=projected_ranges,
            )
        )

    return BuildResult(rows=rows, dropped=dropped, source_counts=source_counts)


def write_manifest(repo_root: Path, result: BuildResult) -> Path:
    manifest_path = repo_root / "dataset_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in result.rows:
            payload = {
                "domain_id": row.domain_id,
                "split": row.split,
                "uniprot": row.uniprot,
                "sequence": row.sequence,
                "ranges": row.ranges,
            }
            handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
    return manifest_path


def load_chain_entries(raw_root: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    path = raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            entries.append(json.loads(line))
    return entries


def load_splits(raw_root: Path) -> dict[str, str]:
    path = raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
    raw_splits = json.loads(path.read_text(encoding="utf-8"))
    split_map = {"train": "train", "validation": "val", "test": "test"}
    return {
        name: split_map[split_name]
        for split_name, names in raw_splits.items()
        for name in names
    }


def load_sifts(raw_root: Path) -> dict[str, SiftsMapping]:
    path = raw_root / "SIFTS" / "pdb_chain_uniprot.csv"
    by_chain: dict[str, SiftsMapping] = {}
    with path.open(encoding="utf-8") as handle:
        next(handle)
        reader = csv.DictReader(handle)
        for row in reader:
            chain_name = f"{row['PDB'].lower()}.{row['CHAIN']}"
            by_chain[chain_name] = SiftsMapping(
                uniprot=row["SP_PRIMARY"],
                seqres_start=int(row["RES_BEG"]),
                seqres_end=int(row["RES_END"]),
                uniprot_start=int(row["SP_BEG"]),
                uniprot_end=int(row["SP_END"]),
            )
    return by_chain


def load_cath_ranges(raw_root: Path) -> dict[str, list[tuple[int, int]]]:
    path = (
        raw_root
        / "CATH"
        / "v4_2_0"
        / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    by_chain: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_name, bounds = line.split()
            chain_name = f"{domain_name[:4].lower()}.{domain_name[4]}"
            for chunk in bounds.split(","):
                start_text, end_text = chunk.split("-")
                by_chain[chain_name].append((int(start_text), int(end_text)))
    return {
        chain_name: merge_ranges(ranges)
        for chain_name, ranges in by_chain.items()
    }


def resolve_alphafold_structure(
    raw_root: Path, accession: str
) -> AlphaFoldStructure | None:
    local_v4 = (
        raw_root
        / "AlphaFoldDB"
        / "v4"
        / "swissprot_pdb"
        / f"AF-{accession}-F1-model_v4.pdb.gz"
    )
    if local_v4.exists():
        return parse_alphafold_pdb(accession, read_text_file(local_v4), "local_v4")

    for cached_path in sorted((raw_root / "AlphaFoldDB" / "api").glob(f"AF-{accession}-F1-model_v*.pdb")):
        return parse_alphafold_pdb(accession, cached_path.read_text(encoding="utf-8"), "api_cache")

    try:
        api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
        with urllib.request.urlopen(api_url, timeout=30) as response:
            payload = json.load(response)
        if not payload:
            return None
        pdb_url = payload[0]["pdbUrl"]
        with urllib.request.urlopen(pdb_url, timeout=60) as response:
            pdb_text = decode_text_payload(response.read())
    except (KeyError, IndexError, OSError, urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError):
        return None
    return parse_alphafold_pdb(accession, pdb_text, "api_fetch")


def parse_alphafold_pdb(
    accession: str, pdb_text: str, source: str
) -> AlphaFoldStructure:
    chain_id, seqres_sequence = parse_seqres(pdb_text)
    residue_start, residue_end = parse_dbref(pdb_text, chain_id, accession)

    if seqres_sequence is None or residue_start is None or residue_end is None:
        residue_map = parse_atom_residues(pdb_text, chain_id)
        if not residue_map:
            raise AlphaFoldResolutionError(f"{accession}: no residues parsed from AlphaFold PDB")
        residue_numbers = sorted(residue_map)
        sequence = "".join(residue_map[number] for number in residue_numbers)
        return AlphaFoldStructure(
            accession=accession,
            sequence=sequence,
            residue_start=residue_numbers[0],
            residue_end=residue_numbers[-1],
            source=source,
        )

    expected_length = residue_end - residue_start + 1
    if expected_length != len(seqres_sequence):
        residue_map = parse_atom_residues(pdb_text, chain_id)
        if residue_map and len(residue_map) == expected_length:
            sequence = "".join(residue_map[number] for number in sorted(residue_map))
        else:
            sequence = seqres_sequence
    else:
        sequence = seqres_sequence

    return AlphaFoldStructure(
        accession=accession,
        sequence=sequence,
        residue_start=residue_start,
        residue_end=residue_end,
        source=source,
    )


def parse_seqres(pdb_text: str) -> tuple[str | None, str | None]:
    residues_by_chain: dict[str, list[str]] = defaultdict(list)
    for line in pdb_text.splitlines():
        if not line.startswith("SEQRES"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        chain_id = parts[2]
        residues_by_chain[chain_id].extend(THREE_TO_ONE.get(code, "X") for code in parts[4:])

    if not residues_by_chain:
        return None, None

    chain_id = "A" if "A" in residues_by_chain else sorted(residues_by_chain)[0]
    return chain_id, "".join(residues_by_chain[chain_id])


def parse_dbref(
    pdb_text: str, preferred_chain: str | None, accession: str
) -> tuple[int | None, int | None]:
    selected: tuple[int, int] | None = None
    for line in pdb_text.splitlines():
        if not line.startswith("DBREF"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        chain_id = parts[2]
        if preferred_chain is not None and chain_id != preferred_chain:
            continue
        if parts[5] != "UNP" or parts[6] != accession:
            continue
        selected = (int(parts[8]), int(parts[9]))
        break
    return selected if selected is not None else (None, None)


def parse_atom_residues(
    pdb_text: str, preferred_chain: str | None
) -> dict[int, str]:
    residues: dict[int, str] = {}
    seen_keys: set[tuple[str, int, str]] = set()
    fallback_chain: str | None = None

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        chain_id = line[21].strip() or " "
        if preferred_chain is not None and chain_id != preferred_chain:
            if fallback_chain is None:
                fallback_chain = chain_id
            continue
        resseq = int(line[22:26])
        insertion_code = line[26].strip()
        key = (chain_id, resseq, insertion_code)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        residues[resseq] = THREE_TO_ONE.get(line[17:20].strip(), "X")

    if residues or preferred_chain is None:
        return residues

    return parse_atom_residues(pdb_text, fallback_chain)


def read_text_file(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def decode_text_payload(payload: bytes) -> str:
    if payload[:2] == b"\x1f\x8b":
        return gzip.decompress(payload).decode("utf-8")
    return payload.decode("utf-8")


def merge_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(ranges)
    merged: list[list[int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]
