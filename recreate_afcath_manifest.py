#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


ALPHAFOLD_FILES = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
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
    "UNK": "X",
}


@dataclass(frozen=True)
class SiftsSegment:
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures "
            "and write dataset_manifest.jsonl."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root containing raw/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output manifest path. Defaults to <root>/dataset_manifest.jsonl.",
    )
    return parser.parse_args()


def parse_invbench_name(name: str) -> tuple[str, str]:
    pdb_id, chain = name.split(".", 1)
    return pdb_id.upper(), chain


def as_int(value: str | None) -> int | None:
    if value is None:
        return None
    value = str(value).strip()
    if value in {"", "None", "nan"}:
        return None
    return int(value)


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def load_split_lookup(path: Path) -> dict[str, str]:
    split_map = read_json(path)
    lookup: dict[str, str] = {}
    for source_split, target_split in (
        ("train", "train"),
        ("validation", "val"),
        ("test", "test"),
    ):
        for name in split_map[source_split]:
            lookup[name] = target_split
    return lookup


def load_chain_entries(path: Path, split_lookup: dict[str, str]) -> list[dict]:
    entries: list[dict] = []
    with path.open() as handle:
        for line in handle:
            entry = json.loads(line)
            if entry["name"] in split_lookup:
                entries.append(entry)
    return entries


def load_sifts_segments(path: Path) -> dict[tuple[str, str], list[SiftsSegment]]:
    mapping: dict[tuple[str, str], list[SiftsSegment]] = {}
    with path.open(newline="") as handle:
        rows = csv.DictReader(line for line in handle if not line.startswith("#"))
        for row in rows:
            res_beg = as_int(row.get("RES_BEG"))
            res_end = as_int(row.get("RES_END"))
            sp_beg = as_int(row.get("SP_BEG"))
            sp_end = as_int(row.get("SP_END"))
            if None in (res_beg, res_end, sp_beg, sp_end):
                continue
            key = (row["PDB"].upper(), row["CHAIN"])
            mapping.setdefault(key, []).append(
                SiftsSegment(
                    uniprot=row["SP_PRIMARY"],
                    res_beg=res_beg,
                    res_end=res_end,
                    sp_beg=sp_beg,
                    sp_end=sp_end,
                )
            )
    return mapping


def parse_cath_boundary_line(line: str) -> tuple[str, list[tuple[int, int]]] | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    domain_id, _, ranges = line.partition("\t")
    if not ranges:
        parts = line.split()
        if len(parts) < 2:
            return None
        domain_id, ranges = parts[0], parts[1]
    segments: list[tuple[int, int]] = []
    for part in ranges.split(","):
        start_text, _, end_text = part.partition("-")
        if not start_text or not end_text:
            continue
        segments.append((int(start_text), int(end_text)))
    if not segments:
        return None
    return domain_id, segments


def load_cath_domain_boundaries(path: Path) -> dict[str, list[tuple[int, int]]]:
    boundaries: dict[str, list[tuple[int, int]]] = {}
    with path.open() as handle:
        for line in handle:
            parsed = parse_cath_boundary_line(line)
            if parsed is not None:
                boundaries[parsed[0]] = parsed[1]
    return boundaries


def cath_domains_for_chain(
    pdb_id: str, chain: str, boundaries: dict[str, list[tuple[int, int]]]
) -> list[str]:
    pdb_id = pdb_id.lower()
    return sorted(
        domain_id
        for domain_id in boundaries
        if len(domain_id) >= 7 and domain_id[:4] == pdb_id and domain_id[4] == chain
    )


def domain_length(segments: Iterable[tuple[int, int]]) -> int:
    return sum(end - start + 1 for start, end in segments)


def pick_cath_domain(
    domain_ids: list[str],
    boundaries: dict[str, list[tuple[int, int]]],
    seq: str | None = None,
) -> str | None:
    if not domain_ids:
        return None
    if len(domain_ids) == 1 or seq is None:
        return domain_ids[0]
    target = len(seq)
    return min(
        domain_ids,
        key=lambda domain_id: abs(domain_length(boundaries[domain_id]) - target),
    )


def merge_ranges(ranges: list[tuple[int, int]]) -> list[list[int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def map_seqres_range(
    start: int, end: int, segments: list[SiftsSegment]
) -> list[tuple[str, int, int]]:
    mapped: list[tuple[str, int, int]] = []
    for segment in segments:
        lo = max(start, segment.res_beg)
        hi = min(end, segment.res_end)
        if lo > hi:
            continue
        sp_lo = segment.sp_beg + (lo - segment.res_beg)
        sp_hi = segment.sp_beg + (hi - segment.res_beg)
        mapped.append((segment.uniprot, sp_lo, sp_hi))
    return mapped


def uniprot_ranges_for_segments(
    seqres_ranges: list[tuple[int, int]], segments: list[SiftsSegment]
) -> list[tuple[str, list[list[int]]]]:
    by_uniprot: dict[str, list[tuple[int, int]]] = {}
    for start, end in seqres_ranges:
        for uniprot, sp_start, sp_end in map_seqres_range(start, end, segments):
            by_uniprot.setdefault(uniprot, []).append((sp_start, sp_end))
    return [
        (uniprot, merge_ranges(ranges)) for uniprot, ranges in by_uniprot.items()
    ]


def resolve_invbench_domain_mapping(
    name: str,
    seq: str,
    sifts_segments: dict[tuple[str, str], list[SiftsSegment]],
    cath_boundaries: dict[str, list[tuple[int, int]]],
) -> tuple[str, list[list[int]]] | None:
    pdb_id, chain = parse_invbench_name(name)
    chain_segments = sifts_segments.get((pdb_id, chain), [])
    domain_ids = cath_domains_for_chain(pdb_id, chain, cath_boundaries)
    chosen = pick_cath_domain(domain_ids, cath_boundaries, seq=seq)
    if chosen is None:
        return None
    mapped = uniprot_ranges_for_segments(cath_boundaries[chosen], chain_segments)
    if not mapped:
        return None
    if len(mapped) != 1:
        # This dataset sample only includes chains with a single resolved accession.
        return None
    return mapped[0]


def build_alphafold_index(path: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for pattern in ("AF-*-model_*.pdb", "AF-*-model_*.pdb.gz"):
        for pdb_path in sorted(path.glob(pattern)):
            parts = pdb_path.name.split("-")
            if len(parts) >= 3 and parts[0] == "AF":
                index.setdefault(parts[1], pdb_path)
    return index


def cached_structure(uniprot: str, cache_dir: Path) -> Path | None:
    matches = sorted(cache_dir.glob(f"AF-{uniprot}-*.pdb*"))
    return matches[0] if matches else None


def download_bytes(url: str, timeout: int = 60) -> bytes | None:
    request = Request(url, headers={"User-Agent": "bioverse-experiments"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except (HTTPError, URLError, TimeoutError):
        return None


def pick_api_prediction_entry(
    payload: list[dict], ranges: list[list[int]] | None = None
) -> dict | None:
    if not payload:
        return None
    if not ranges:
        return payload[0]
    min_start = min(start for start, _ in ranges)
    max_end = max(end for _, end in ranges)
    covering = []
    for entry in payload:
        start = entry.get("uniprotStart")
        end = entry.get("uniprotEnd")
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and start <= min_start
            and end >= max_end
        ):
            covering.append(entry)
    if not covering:
        return None
    return min(
        covering,
        key=lambda entry: (
            entry["uniprotEnd"] - entry["uniprotStart"],
            entry["entryId"],
        ),
    )


def fetch_alphafold_structure(
    uniprot: str, cache_dir: Path, ranges: list[list[int]] | None = None
) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cached_structure(uniprot, cache_dir)
    if cached is not None:
        return cached

    for version in ("v6", "v4", "v5"):
        url = f"{ALPHAFOLD_FILES}/AF-{uniprot}-F1-model_{version}.pdb"
        data = download_bytes(url)
        if not data:
            continue
        dest = cache_dir / Path(urlparse(url).path).name
        dest.write_bytes(data)
        return dest

    api_data = download_bytes(ALPHAFOLD_API.format(uniprot=uniprot), timeout=30)
    if not api_data:
        return None
    try:
        payload = json.loads(api_data.decode("utf-8"))
    except json.JSONDecodeError:
        return None
    entry = pick_api_prediction_entry(payload, ranges=ranges)
    if entry is None:
        return None
    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        return None
    pdb_bytes = download_bytes(pdb_url)
    if not pdb_bytes:
        return None
    start = entry.get("uniprotStart")
    end = entry.get("uniprotEnd")
    entry_id = entry.get("entryId", "api")
    if isinstance(start, int) and isinstance(end, int):
        dest = cache_dir / f"AF-{uniprot}-{entry_id}-{start}-{end}.pdb"
    else:
        dest = cache_dir / f"AF-{uniprot}-{entry_id}.pdb"
    dest.write_bytes(pdb_bytes)
    return dest


def resolve_alphafold_structure(
    uniprot: str,
    ranges: list[list[int]],
    local_index: dict[str, Path],
    api_cache_dir: Path,
) -> Path | None:
    if uniprot in local_index:
        return local_index[uniprot]
    cached = cached_structure(uniprot, api_cache_dir)
    if cached is not None:
        return cached
    return fetch_alphafold_structure(uniprot, api_cache_dir, ranges=ranges)


def open_maybe_gzip(path: Path):
    with path.open("rb") as handle:
        magic = handle.read(2)
    if path.suffix == ".gz" or magic == b"\x1f\x8b":
        return gzip.open(path, "rt")
    return path.open()


def parse_pdb_sequence(path: Path) -> list[tuple[int, str]]:
    residues: list[tuple[int, str]] = []
    seen: set[tuple[str, int, str]] = set()
    with open_maybe_gzip(path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            resname = line[17:20].strip().upper()
            chain = line[21].strip()
            resseq_text = line[22:26].strip()
            icode = line[26].strip()
            if not resseq_text:
                continue
            try:
                resseq = int(resseq_text)
            except ValueError:
                continue
            key = (chain, resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            residues.append((resseq, THREE_TO_ONE.get(resname, "X")))
    residues.sort(key=lambda item: item[0])
    return residues


def crop_sequence(residues: list[tuple[int, str]], ranges: list[list[int]]) -> str:
    pieces: list[str] = []
    for start, end in ranges:
        pieces.extend(aa for residue_number, aa in residues if start <= residue_number <= end)
    return "".join(pieces)


def generate_manifest(root: Path, output_path: Path) -> dict[str, object]:
    invbench_dir = root / "raw" / "ProteinInvBench" / "data" / "cath4.2"
    sifts_path = root / "raw" / "SIFTS" / "pdb_chain_uniprot.csv"
    cath_path = (
        root
        / "raw"
        / "CATH"
        / "v4_2_0"
        / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    local_af_dir = root / "raw" / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    api_af_dir = root / "raw" / "AlphaFoldDB" / "api"

    split_lookup = load_split_lookup(invbench_dir / "chain_set_splits.json")
    entries = load_chain_entries(invbench_dir / "chain_set.jsonl", split_lookup)
    sifts_segments = load_sifts_segments(sifts_path)
    cath_boundaries = load_cath_domain_boundaries(cath_path)
    local_index = build_alphafold_index(local_af_dir)

    output_rows: list[dict[str, object]] = []
    skipped = {
        "no_domain_or_uniprot": [],
        "no_structure": [],
        "empty_crop": [],
    }

    for entry in entries:
        mapping = resolve_invbench_domain_mapping(
            entry["name"], entry["seq"], sifts_segments, cath_boundaries
        )
        if mapping is None:
            skipped["no_domain_or_uniprot"].append(entry["name"])
            continue
        uniprot, ranges = mapping
        structure_path = resolve_alphafold_structure(
            uniprot, ranges, local_index, api_af_dir
        )
        if structure_path is None:
            skipped["no_structure"].append(entry["name"])
            continue
        cropped_sequence = crop_sequence(parse_pdb_sequence(structure_path), ranges)
        if not cropped_sequence:
            skipped["empty_crop"].append(entry["name"])
            continue
        output_rows.append(
            {
                "domain_id": entry["name"],
                "split": split_lookup[entry["name"]],
                "uniprot": uniprot,
                "sequence": cropped_sequence,
                "ranges": ranges,
            }
        )

    with output_path.open("w") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "total_input": len(entries),
        "written": len(output_rows),
        "skipped": skipped,
    }


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output_path = (args.output or (root / "dataset_manifest.jsonl")).resolve()
    summary = generate_manifest(root, output_path)
    json.dump(summary, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
