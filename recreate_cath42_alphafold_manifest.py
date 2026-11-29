#!/usr/bin/env python3
"""Rebuild the ProteinInvBench CATH 4.2 subset on AlphaFold structures.

The local `raw/` directory contains a fixed 100-chain subsample from the
ProteinInvBench CATH 4.2 release together with the minimal side data needed to
project CATH domain boundaries onto UniProt numbering and crop AlphaFold
structures to those residue ranges.

Output:
    dataset_manifest.jsonl

Each line is a JSON object with:
    {
      "domain_id": "<ProteinInvBench chain name>",
      "split": "train|val|test",
      "uniprot": "<Swiss-Prot accession>",
      "sequence": "<cropped AlphaFold sequence>",
      "ranges": [[start, end], ...]
    }
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen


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


@dataclass(frozen=True)
class SiftsRow:
    uniprot: str
    offset: int


Range = tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root containing raw/ and the output manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output path. Defaults to <root>/dataset_manifest.jsonl.",
    )
    return parser.parse_args()


def read_chain_entries(path: Path) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    with path.open() as handle:
        for line in handle:
            entry = json.loads(line)
            entries[entry["name"]] = entry
    return entries


def read_splits(path: Path) -> dict[str, str]:
    raw_splits = json.loads(path.read_text())
    split_map = {"train": "train", "validation": "val", "test": "test"}
    result: dict[str, str] = {}
    for source_name, target_name in split_map.items():
        for chain_name in raw_splits[source_name]:
            result[chain_name] = target_name
    return result


def read_sifts(path: Path) -> dict[str, SiftsRow]:
    rows: dict[str, SiftsRow] = {}
    with path.open() as handle:
        reader = csv.DictReader(
            line for line in handle if not line.startswith("#")
        )
        for row in reader:
            if not (row["SP_PRIMARY"] and row["RES_BEG"] and row["SP_BEG"]):
                continue
            chain_name = f"{row['PDB']}.{row['CHAIN']}"
            offset = int(row["SP_BEG"]) - int(row["RES_BEG"])
            rows[chain_name] = SiftsRow(uniprot=row["SP_PRIMARY"], offset=offset)
    return rows


def parse_boundary_spec(spec: str) -> list[Range]:
    segments = []
    for part in spec.split(","):
        start_text, end_text = part.split("-")
        segments.append((int(start_text), int(end_text)))
    return segments


def read_cath_boundaries(path: Path) -> dict[str, list[list[Range]]]:
    boundaries: dict[str, list[list[Range]]] = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            domain_id, spec = line.rstrip("\n").split("\t")
            chain_name = f"{domain_id[:4]}.{domain_id[4]}"
            boundaries[chain_name].append(parse_boundary_spec(spec))
    return dict(boundaries)


def merge_ranges(ranges: Iterable[Range]) -> list[Range]:
    sorted_ranges = sorted(ranges)
    if not sorted_ranges:
        return []

    merged: list[list[int]] = [[sorted_ranges[0][0], sorted_ranges[0][1]]]
    for start, end in sorted_ranges[1:]:
        if start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def range_length(ranges: Iterable[Range]) -> int:
    return sum(end - start + 1 for start, end in ranges)


def choose_domain_ranges(
    chain_name: str,
    entry: dict,
    cath_boundaries: dict[str, list[list[Range]]],
) -> tuple[list[Range] | None, str]:
    candidates = cath_boundaries.get(chain_name)
    if not candidates:
        return None, "no_cath"

    if len(candidates) == 1:
        return merge_ranges(candidates[0]), "single_domain"

    # Prefer an exact length match if one candidate already reproduces the
    # released ProteinInvBench structure; otherwise keep the union of the
    # chain's CATH-assigned residues to stay deterministic for multi-domain
    # chains whose original single-domain choice is not explicit in the raw
    # subset metadata.
    entry_length = len(entry["seq"])
    exact_matches = [candidate for candidate in candidates if range_length(candidate) == entry_length]
    if len(exact_matches) == 1:
        return merge_ranges(exact_matches[0]), "single_domain_length_match"

    union_ranges = [segment for candidate in candidates for segment in candidate]
    return merge_ranges(union_ranges), "union_of_chain_domains"


def projected_uniprot_ranges(seqres_ranges: Iterable[Range], offset: int) -> list[Range]:
    return merge_ranges((start + offset, end + offset) for start, end in seqres_ranges)


def alpha_fold_paths(root: Path, accession: str) -> tuple[Path, list[Path]]:
    v4_path = root / "raw" / "AlphaFoldDB" / "v4" / "swissprot_pdb" / f"AF-{accession}-F1-model_v4.pdb.gz"
    api_matches = sorted(
        (root / "raw" / "AlphaFoldDB" / "api").glob(f"AF-{accession}-F1-model_*.pdb")
    )
    return v4_path, api_matches


def fetch_alphafold_api_pdb(root: Path, accession: str) -> Path | None:
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    cache_dir = Path(tempfile.gettempdir()) / "bioverse-experiments-alphafold-api-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        with urlopen(api_url) as response:
            records = json.load(response)
        if not records:
            return None
        pdb_url = records[0].get("pdbUrl")
        if not pdb_url:
            return None
        remote_name = Path(urlparse(pdb_url).path).name
        suffix = "".join(Path(remote_name).suffixes) or ".pdb"
        filename = f"AF-{accession}-F1-model_api{suffix}"
        output_path = cache_dir / filename
        if not output_path.exists():
            with urlopen(pdb_url) as response:
                output_path.write_bytes(response.read())
        return output_path
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None


def open_structure_file(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def load_alphafold_sequence(root: Path, accession: str) -> tuple[dict[int, str] | None, str | None]:
    v4_path, api_matches = alpha_fold_paths(root, accession)
    structure_path: Path | None = None

    if v4_path.exists():
        structure_path = v4_path
    elif api_matches:
        structure_path = api_matches[0]
    else:
        structure_path = fetch_alphafold_api_pdb(root, accession)

    if structure_path is None or not structure_path.exists():
        return None, None

    residue_map: dict[int, str] = {}
    with open_structure_file(structure_path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            residue_number = int(line[22:26])
            residue_map.setdefault(residue_number, AA3_TO_1.get(line[17:20].strip(), "X"))

    if not residue_map:
        return None, None
    return residue_map, structure_path.name


def clip_ranges_to_structure(ranges: Iterable[Range], residue_numbers: set[int]) -> list[Range]:
    if not residue_numbers:
        return []

    min_residue = min(residue_numbers)
    max_residue = max(residue_numbers)
    clipped: list[Range] = []
    for start, end in ranges:
        clipped_start = max(start, min_residue)
        clipped_end = min(end, max_residue)
        if clipped_start <= clipped_end:
            clipped.append((clipped_start, clipped_end))
    return merge_ranges(clipped)


def materialize_sequence(residue_map: dict[int, str], ranges: Iterable[Range]) -> str | None:
    letters: list[str] = []
    for start, end in ranges:
        for residue_number in range(start, end + 1):
            aa = residue_map.get(residue_number)
            if aa is None:
                return None
            letters.append(aa)
    return "".join(letters)


def build_manifest(root: Path, output_path: Path) -> Counter:
    raw_root = root / "raw"
    entries = read_chain_entries(raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl")
    split_by_name = read_splits(raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json")
    sifts = read_sifts(raw_root / "SIFTS" / "pdb_chain_uniprot.csv")
    cath_boundaries = read_cath_boundaries(
        raw_root / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )

    stats: Counter = Counter()
    manifest_rows: list[dict] = []

    for chain_name, split_name in split_by_name.items():
        entry = entries.get(chain_name)
        if entry is None:
            stats["drop_missing_entry"] += 1
            continue

        seqres_ranges, selection_mode = choose_domain_ranges(chain_name, entry, cath_boundaries)
        if seqres_ranges is None:
            stats["drop_no_cath"] += 1
            continue
        stats[f"selection_{selection_mode}"] += 1

        sifts_row = sifts.get(chain_name)
        if sifts_row is None:
            stats["drop_no_uniprot"] += 1
            continue

        residue_map, structure_name = load_alphafold_sequence(root, sifts_row.uniprot)
        if residue_map is None:
            stats["drop_no_alphafold_structure"] += 1
            continue

        uniprot_ranges = projected_uniprot_ranges(seqres_ranges, sifts_row.offset)
        clipped_ranges = clip_ranges_to_structure(uniprot_ranges, set(residue_map))
        if not clipped_ranges:
            stats["drop_empty_after_clipping"] += 1
            continue

        sequence = materialize_sequence(residue_map, clipped_ranges)
        if sequence is None:
            stats["drop_internal_residue_gap"] += 1
            continue

        if clipped_ranges != uniprot_ranges:
            stats["terminal_range_clips"] += 1

        manifest_rows.append(
            {
                "domain_id": chain_name,
                "split": split_name,
                "uniprot": sifts_row.uniprot,
                "sequence": sequence,
                "ranges": [[start, end] for start, end in clipped_ranges],
            }
        )
        stats["kept"] += 1
        if structure_name is not None:
            if structure_name.endswith(".pdb.gz"):
                stats["structures_local_v4"] += 1
            else:
                stats["structures_local_or_fetched_api"] += 1

    with output_path.open("w") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, separators=(",", ":")))
            handle.write("\n")

    stats["total_manifest_rows"] = len(manifest_rows)
    return stats


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_path = args.output.resolve() if args.output is not None else root / "dataset_manifest.jsonl"
    stats = build_manifest(root, output_path)
    print(json.dumps({"output": str(output_path), "stats": dict(stats)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
