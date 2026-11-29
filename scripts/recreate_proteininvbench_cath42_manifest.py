#!/usr/bin/env python3
"""Recreate the ProteinInvBench CATH 4.2 manifest on AlphaFold structures.

This script relies only on the fixed raw inputs already present in the task
repository. ProteinInvBench entries are PDB chains, so when a chain has
multiple CATH domain records we treat the chain's CATH annotation as the union
of those CATH chopped segments before projecting them onto UniProt residue
numbers with SIFTS.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse


AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "ASX": "B",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLX": "Z",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "PYL": "O",
    "SEC": "U",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "UNK": "X",
    "VAL": "V",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Task repository root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output manifest path. Defaults to <root>/dataset_manifest.jsonl.",
    )
    return parser.parse_args()


def merge_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    sorted_ranges = sorted(ranges)
    if not sorted_ranges:
        return []

    merged: list[list[int]] = [[sorted_ranges[0][0], sorted_ranges[0][1]]]
    for start, end in sorted_ranges[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def load_chain_names(chain_set_path: Path) -> list[str]:
    names: list[str] = []
    with chain_set_path.open() as handle:
        for line in handle:
            names.append(json.loads(line)["name"])
    return names


def load_split_lookup(split_path: Path) -> dict[str, str]:
    split_alias = {"train": "train", "validation": "val", "test": "test"}
    with split_path.open() as handle:
        raw_splits = json.load(handle)

    lookup: dict[str, str] = {}
    for raw_split, chains in raw_splits.items():
        manifest_split = split_alias[raw_split]
        for chain in chains:
            lookup[chain] = manifest_split
    return lookup


def load_sifts_rows(sifts_path: Path) -> dict[str, list[dict[str, int | str]]]:
    by_chain: dict[str, list[dict[str, int | str]]] = defaultdict(list)
    with sifts_path.open() as handle:
        next(handle)  # comment header with release metadata
        reader = csv.DictReader(handle)
        for row in reader:
            row = {key: value.strip() for key, value in row.items()}
            chain_name = f"{row['PDB']}.{row['CHAIN']}"
            by_chain[chain_name].append(
                {
                    "uniprot": row["SP_PRIMARY"],
                    "res_beg": int(row["RES_BEG"]),
                    "res_end": int(row["RES_END"]),
                    "sp_beg": int(row["SP_BEG"]),
                    "sp_end": int(row["SP_END"]),
                }
            )

    for rows in by_chain.values():
        rows.sort(key=lambda row: (int(row["res_beg"]), int(row["res_end"])))
    return by_chain


def load_cath_ranges(cath_path: Path) -> dict[str, list[tuple[int, int]]]:
    by_chain: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with cath_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            domain_id, boundary_text = line.split()[:2]
            chain_name = f"{domain_id[:4]}.{domain_id[4]}"
            for segment in boundary_text.split(","):
                start, end = map(int, segment.split("-"))
                by_chain[chain_name].append((start, end))

    return {chain: merge_ranges(ranges) for chain, ranges in by_chain.items()}


def project_ranges_to_uniprot(
    chain_name: str,
    chain_ranges: list[tuple[int, int]],
    sifts_rows: dict[str, list[dict[str, int | str]]],
) -> tuple[str | None, list[tuple[int, int]]]:
    rows = sifts_rows.get(chain_name)
    if not rows:
        return None, []

    accessions = {str(row["uniprot"]) for row in rows}
    if len(accessions) != 1:
        return None, []
    accession = next(iter(accessions))

    projected: list[tuple[int, int]] = []
    for range_start, range_end in chain_ranges:
        for row in rows:
            overlap_start = max(range_start, int(row["res_beg"]))
            overlap_end = min(range_end, int(row["res_end"]))
            if overlap_start > overlap_end:
                continue

            sp_start = int(row["sp_beg"]) + (overlap_start - int(row["res_beg"]))
            sp_end = int(row["sp_beg"]) + (overlap_end - int(row["res_beg"]))
            projected.append((sp_start, sp_end))

    return accession, merge_ranges(projected)


class AlphaFoldResolver:
    def __init__(self, root: Path) -> None:
        self.swissprot_dir = root / "raw/AlphaFoldDB/v4/swissprot_pdb"
        self.api_cache_dir = root / "raw/AlphaFoldDB/api"
        self.api_cache_dir.mkdir(parents=True, exist_ok=True)

    def resolve(self, accession: str) -> Path | None:
        local_v4 = self.swissprot_dir / f"AF-{accession}-F1-model_v4.pdb.gz"
        if local_v4.exists():
            return local_v4

        cached_api_files = sorted(self.api_cache_dir.glob(f"AF-{accession}-F1-model_v*.pdb"))
        if cached_api_files:
            return cached_api_files[0]

        return self._fetch_from_api(accession)

    def _fetch_from_api(self, accession: str) -> Path | None:
        api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
        try:
            with urllib.request.urlopen(api_url) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
        except urllib.error.URLError:
            return None

        if not payload:
            return None

        pdb_url = payload[0].get("pdbUrl")
        if not pdb_url:
            return None

        pdb_name = Path(urlparse(pdb_url).path).name
        if not pdb_name.startswith(f"AF-{accession}-F1-"):
            return None

        target_path = self.api_cache_dir / pdb_name
        if target_path.exists():
            return target_path

        try:
            with urllib.request.urlopen(pdb_url) as response, target_path.open("wb") as output_handle:
                output_handle.write(response.read())
        except urllib.error.URLError:
            return None
        return target_path


def load_alphafold_sequence(structure_path: Path) -> dict[int, str]:
    opener = gzip.open if structure_path.suffix == ".gz" else open
    residues: dict[int, str] = {}
    seen: set[tuple[str, int, str]] = set()
    first_chain: str | None = None

    with opener(structure_path, "rt") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue

            chain_id = line[21].strip() or "A"
            if first_chain is None:
                first_chain = chain_id
            if chain_id != first_chain:
                continue

            residue_number = int(line[22:26])
            insertion_code = line[26].strip()
            residue_key = (chain_id, residue_number, insertion_code)
            if residue_key in seen:
                continue
            seen.add(residue_key)

            residue_name = line[17:20].strip()
            residues[residue_number] = AA3_TO_1.get(residue_name, "X")

    return residues


def build_manifest(root: Path, output_path: Path) -> tuple[int, dict[str, int]]:
    chain_names = load_chain_names(root / "raw/ProteinInvBench/data/cath4.2/chain_set.jsonl")
    split_lookup = load_split_lookup(root / "raw/ProteinInvBench/data/cath4.2/chain_set_splits.json")
    sifts_rows = load_sifts_rows(root / "raw/SIFTS/pdb_chain_uniprot.csv")
    cath_ranges = load_cath_ranges(
        root / "raw/CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    alphafold = AlphaFoldResolver(root)

    drop_counts: dict[str, int] = defaultdict(int)
    rows_written = 0

    with output_path.open("w") as output_handle:
        for chain_name in sorted(chain_names):
            chain_ranges = cath_ranges.get(chain_name)
            if not chain_ranges:
                drop_counts["no_domain"] += 1
                continue

            accession, uniprot_ranges = project_ranges_to_uniprot(chain_name, chain_ranges, sifts_rows)
            if not accession or not uniprot_ranges:
                drop_counts["no_uniprot"] += 1
                continue

            structure_path = alphafold.resolve(accession)
            if structure_path is None:
                drop_counts["no_alphafold_structure"] += 1
                continue

            residue_map = load_alphafold_sequence(structure_path)
            expected_residues = sum(end - start + 1 for start, end in uniprot_ranges)
            sequence = "".join(
                residue_map[position]
                for start, end in uniprot_ranges
                for position in range(start, end + 1)
                if position in residue_map
            )
            if len(sequence) != expected_residues:
                drop_counts["incomplete_alphafold_coverage"] += 1
                continue

            row = {
                "domain_id": chain_name,
                "split": split_lookup[chain_name],
                "uniprot": accession,
                "sequence": sequence,
                "ranges": [[start, end] for start, end in uniprot_ranges],
            }
            output_handle.write(json.dumps(row) + "\n")
            rows_written += 1

    return rows_written, dict(sorted(drop_counts.items()))


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output_path = args.output.resolve() if args.output else root / "dataset_manifest.jsonl"

    rows_written, drop_counts = build_manifest(root, output_path)
    total_dropped = sum(drop_counts.values())
    print(
        f"Wrote {rows_written} manifest rows to {output_path} "
        f"({total_dropped} chains dropped: {drop_counts})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
