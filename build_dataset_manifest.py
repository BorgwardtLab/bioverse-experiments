#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold."""

from __future__ import annotations

import csv
import gzip
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable, NamedTuple

REPO_ROOT = Path(__file__).resolve().parent
RAW = REPO_ROOT / "raw"

INVBENCH_DIR = RAW / "ProteinInvBench" / "data" / "cath4.2"
CHAIN_SET = INVBENCH_DIR / "chain_set.jsonl"
SPLITS = INVBENCH_DIR / "chain_set_splits.json"
SIFTS_CSV = RAW / "SIFTS" / "pdb_chain_uniprot.csv"
CATH_BOUNDARIES = RAW / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
AF_LOCAL = RAW / "AlphaFoldDB" / "v4" / "swissprot_pdb"
AF_API_CACHE = RAW / "AlphaFoldDB" / "api"
OUTPUT = REPO_ROOT / "dataset_manifest.jsonl"

ALPHAFOLD_FILES = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"

AA3TO1 = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}


class SiftsSegment(NamedTuple):
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


def parse_invbench_name(name: str) -> tuple[str, str]:
    pdb_id, chain = name.split(".", 1)
    return pdb_id.upper(), chain


def _as_int(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if value in ("", "None", "nan"):
        return None
    return int(value)


def load_sifts_segments(path: Path = SIFTS_CSV) -> dict[tuple[str, str], list[SiftsSegment]]:
    mapping: dict[tuple[str, str], list[SiftsSegment]] = defaultdict(list)
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "PDB":
                continue
            pdb_id = row[0].upper()
            chain = row[1]
            uniprot = row[2]
            res_beg = _as_int(row[3])
            res_end = _as_int(row[4])
            sp_beg = _as_int(row[7])
            sp_end = _as_int(row[8])
            if None in (res_beg, res_end, sp_beg, sp_end):
                continue
            mapping[(pdb_id, chain)].append(
                SiftsSegment(uniprot, res_beg, res_end, sp_beg, sp_end)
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
        start, _, end = part.partition("-")
        if not start or not end:
            continue
        segments.append((int(start), int(end)))
    if not segments:
        return None
    return domain_id, segments


def load_cath_domain_boundaries(path: Path = CATH_BOUNDARIES) -> dict[str, list[tuple[int, int]]]:
    boundaries: dict[str, list[tuple[int, int]]] = {}
    with open(path) as handle:
        for line in handle:
            parsed = parse_cath_boundary_line(line)
            if parsed is not None:
                boundaries[parsed[0]] = parsed[1]
    return boundaries


def cath_domains_for_chain(
    pdb_id: str, chain: str, boundaries: dict[str, list[tuple[int, int]]]
) -> list[str]:
    pdb_id = pdb_id.lower()
    chain_char = chain[0] if chain else "0"
    return sorted(
        domain_id
        for domain_id in boundaries
        if len(domain_id) >= 7
        and domain_id[:4] == pdb_id
        and domain_id[4] == chain_char
    )


def domain_length(segments: list[tuple[int, int]]) -> int:
    return sum(end - start + 1 for start, end in segments)


def pick_cath_domain(
    domain_ids: list[str],
    boundaries: dict[str, list[tuple[int, int]]],
    seq: str | None,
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


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def map_seqres_range(
    start: int, end: int, segments: list[SiftsSegment]
) -> list[tuple[str, int, int]]:
    mapped = []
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
) -> list[tuple[str, list[tuple[int, int]]]]:
    by_uniprot: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for start, end in seqres_ranges:
        for uniprot, sp_start, sp_end in map_seqres_range(start, end, segments):
            by_uniprot[uniprot].append((sp_start, sp_end))
    return [
        (uniprot, merge_ranges(ranges)) for uniprot, ranges in by_uniprot.items()
    ]


def resolve_domain_mapping(
    name: str,
    sifts_segments: dict[tuple[str, str], list[SiftsSegment]],
    cath_boundaries: dict[str, list[tuple[int, int]]],
    seq: str,
) -> list[tuple[str, list[tuple[int, int]]]] | None:
    pdb_id, chain = parse_invbench_name(name)
    segments = sifts_segments.get((pdb_id, chain), [])
    domain_ids = cath_domains_for_chain(pdb_id, chain, cath_boundaries)
    if not domain_ids:
        return None
    chosen = pick_cath_domain(domain_ids, cath_boundaries, seq)
    if chosen is None:
        return None
    mapped = uniprot_ranges_for_segments(cath_boundaries[chosen], segments)
    return mapped or None


def build_alphafold_index(path: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for suffix in ("-F1-model_v4.pdb", "-F1-model_v4.pdb.gz"):
        for pdb_path in path.glob(f"AF-*{suffix}"):
            accession = pdb_path.name.split("-")[1]
            index.setdefault(accession, pdb_path)
    return index


def _cached_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cached = sorted(cache_dir.glob(f"AF-{uniprot}-*.pdb*"))
    return cached[0] if cached else None


def _direct_alphafold_urls(uniprot: str) -> list[str]:
    return [
        f"{ALPHAFOLD_FILES}/AF-{uniprot}-F1-model_{version}.pdb"
        for version in ("v6", "v4", "v5")
    ]


def fetch_alphafold_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _cached_structure(uniprot, cache_dir)
    if cached is not None:
        return cached

    for url in _direct_alphafold_urls(uniprot):
        dest = cache_dir / url.rsplit("/", 1)[-1]
        if dest.exists():
            return dest
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                if response.status != 200:
                    continue
                dest.write_bytes(response.read())
            return dest
        except OSError:
            continue

    try:
        with urllib.request.urlopen(
            ALPHAFOLD_API.format(uniprot=uniprot), timeout=30
        ) as response:
            if response.status != 200:
                return None
            entries = json.loads(response.read().decode())
    except OSError:
        return None

    if not entries:
        return None
    pdb_url = entries[0].get("pdbUrl")
    if not pdb_url:
        return None
    dest = cache_dir / pdb_url.rsplit("/", 1)[-1]
    if dest.exists():
        return dest
    try:
        with urllib.request.urlopen(pdb_url, timeout=60) as response:
            if response.status != 200:
                return None
            body = response.read()
            if not body:
                return None
            dest.write_bytes(body)
        return dest
    except OSError:
        return None


def resolve_alphafold_structure(
    uniprot: str,
    local_index: dict[str, Path],
    api_cache_dir: Path,
) -> Path | None:
    if uniprot in local_index:
        return local_index[uniprot]
    cached = _cached_structure(uniprot, api_cache_dir)
    if cached is not None:
        return cached
    return fetch_alphafold_structure(uniprot, api_cache_dir)


def pick_alphafold_candidate(
    candidates: list[tuple[str, list[tuple[int, int]]]],
    local_index: dict[str, Path],
    api_cache_dir: Path,
) -> tuple[str, list[tuple[int, int]], Path] | None:
    for uniprot, ranges in candidates:
        path = local_index.get(uniprot)
        if path is not None:
            return uniprot, ranges, path
    for uniprot, ranges in candidates:
        path = resolve_alphafold_structure(uniprot, local_index, api_cache_dir)
        if path is not None:
            return uniprot, ranges, path
    return None


def parse_pdb_sequence(path: Path) -> dict[int, str]:
    """Return UniProt residue number -> one-letter sequence from CA atoms."""
    open_fn = gzip.open if path.suffix == ".gz" else open
    mode = "rt" if path.suffix == ".gz" else "r"
    residues: dict[int, str] = {}
    with open_fn(path, mode) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            resname = line[17:20].strip()
            try:
                resseq = int(line[22:26].strip())
            except ValueError:
                continue
            aa = AA3TO1.get(resname)
            if aa is None:
                continue
            residues[resseq] = aa
    return residues


def crop_sequence(
    residues: dict[int, str], ranges: list[tuple[int, int]]
) -> str | None:
    letters: list[str] = []
    for start, end in ranges:
        for resnum in range(start, end + 1):
            aa = residues.get(resnum)
            if aa is None:
                return None
            letters.append(aa)
    return "".join(letters) if letters else None


def load_split_map() -> dict[str, str]:
    with open(SPLITS) as handle:
        split_data = json.load(handle)
    mapping: dict[str, str] = {}
    for key, names in split_data.items():
        label = "val" if key == "validation" else key
        for name in names:
            mapping[name] = label
    return mapping


def iter_chains() -> Iterable[dict]:
    with open(CHAIN_SET) as handle:
        for line in handle:
            yield json.loads(line)


def main() -> int:
    sifts = load_sifts_segments()
    cath = load_cath_domain_boundaries()
    split_map = load_split_map()
    local_af = build_alphafold_index(AF_LOCAL)

    records: list[dict] = []
    skipped: dict[str, list[str]] = defaultdict(list)

    for entry in iter_chains():
        name = entry["name"]
        seq_ref = entry.get("seq", "")
        split = split_map.get(name)
        if split is None:
            skipped["no_split"].append(name)
            continue

        candidates = resolve_domain_mapping(name, sifts, cath, seq_ref)
        if not candidates:
            skipped["no_domain_or_uniprot"].append(name)
            continue

        picked = pick_alphafold_candidate(candidates, local_af, AF_API_CACHE)
        if picked is None:
            skipped["no_alphafold"].append(name)
            continue

        uniprot, ranges, pdb_path = picked
        residues = parse_pdb_sequence(pdb_path)
        cropped = crop_sequence(residues, ranges)
        if not cropped:
            skipped["empty_crop"].append(name)
            continue

        records.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": uniprot,
                "sequence": cropped,
                "ranges": [list(pair) for pair in ranges],
            }
        )

    with open(OUTPUT, "w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    print(f"Wrote {len(records)} entries to {OUTPUT}")
    if skipped:
        for reason, names in sorted(skipped.items()):
            print(f"  skipped {reason}: {len(names)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())