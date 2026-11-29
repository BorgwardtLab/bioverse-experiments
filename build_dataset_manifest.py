#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold structures."""

from __future__ import annotations

import csv
import gzip
import json
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parent
RAW = REPO_ROOT / "raw"

AA3 = {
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
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
}

ALPHAFOLD_FILES = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"


class SiftsSegment(NamedTuple):
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


def parse_invbench_name(name: str) -> tuple[str, str]:
    pdb_id, chain = name.split(".", 1)
    return pdb_id.upper(), chain


def load_sifts_segments(path: Path) -> dict[tuple[str, str], list[SiftsSegment]]:
    mapping: dict[tuple[str, str], list[SiftsSegment]] = defaultdict(list)
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        next(reader)
        for row in reader:
            if len(row) < 9:
                continue
            pdb_id = row[0].upper()
            chain = row[1]
            uniprot = row[2]
            try:
                res_beg, res_end = int(row[3]), int(row[4])
                sp_beg, sp_end = int(row[7]), int(row[8])
            except ValueError:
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
    segments = []
    for part in ranges.split(","):
        start, _, end = part.partition("-")
        if not start or not end:
            continue
        segments.append((int(start), int(end)))
    if not segments:
        return None
    return domain_id, segments


def load_cath_domain_boundaries(path: Path) -> dict[str, list[tuple[int, int]]]:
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


def uniprot_ranges_for_domain(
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
    seq: str,
    sifts_segments: dict[tuple[str, str], list[SiftsSegment]],
    cath_boundaries: dict[str, list[tuple[int, int]]],
) -> tuple[str, list[tuple[str, list[tuple[int, int]]]]] | None:
    pdb_id, chain = parse_invbench_name(name)
    segments = sifts_segments.get((pdb_id, chain), [])
    if not segments:
        return None
    domain_ids = cath_domains_for_chain(pdb_id, chain, cath_boundaries)
    chosen = pick_cath_domain(domain_ids, cath_boundaries, seq)
    if chosen is None:
        return None
    mapped = uniprot_ranges_for_domain(cath_boundaries[chosen], segments)
    if not mapped:
        return None
    return chosen, mapped


def _cached_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cached = sorted(cache_dir.glob(f"AF-{uniprot}-*.pdb*"))
    return cached[0] if cached else None


def _http_get(url: str, timeout: int = 60) -> bytes | None:
    request = urllib.request.Request(url, headers={"User-Agent": "bioverse-experiments"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return None
            return response.read()
    except (urllib.error.URLError, TimeoutError):
        return None


def fetch_alphafold_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _cached_structure(uniprot, cache_dir)
    if cached is not None:
        return cached

    for version in ("v4", "v6", "v5"):
        url = f"{ALPHAFOLD_FILES}/AF-{uniprot}-F1-model_{version}.pdb"
        dest = cache_dir / f"AF-{uniprot}-F1-model_{version}.pdb"
        if dest.exists():
            return dest
        content = _http_get(url)
        if content:
            dest.write_bytes(content)
            return dest

    api_url = ALPHAFOLD_API.format(uniprot=uniprot)
    content = _http_get(api_url, timeout=30)
    if not content:
        return None
    entries = json.loads(content.decode())
    if not entries:
        return None
    pdb_url = entries[0].get("pdbUrl")
    if not pdb_url:
        return None
    dest = cache_dir / pdb_url.rsplit("/", 1)[-1]
    if dest.exists():
        return dest
    pdb_bytes = _http_get(pdb_url)
    if pdb_bytes:
        dest.write_bytes(pdb_bytes)
        return dest
    return None


def resolve_alphafold_structure(uniprot: str) -> Path | None:
    local_v4 = RAW / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    for suffix in (".pdb.gz", ".pdb"):
        path = local_v4 / f"AF-{uniprot}-F1-model_v4{suffix}"
        if path.exists():
            return path

    api_cache = RAW / "AlphaFoldDB" / "api"
    cached = _cached_structure(uniprot, api_cache)
    if cached is not None:
        return cached

    return fetch_alphafold_structure(uniprot, api_cache)


def load_pdb_residues(path: Path) -> dict[int, str]:
    opener = gzip.open if path.suffix == ".gz" else open
    residues: dict[int, str] = {}
    with opener(path, "rt") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            resseq = int(line[22:26].strip())
            residues[resseq] = AA3.get(line[17:20].strip(), "X")
    return residues


def crop_sequence(residues: dict[int, str], ranges: list[tuple[int, int]]) -> str | None:
    letters = []
    for start, end in ranges:
        for pos in range(start, end + 1):
            if pos not in residues:
                return None
            letters.append(residues[pos])
    if not letters:
        return None
    return "".join(letters)


def load_splits(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text())
    out: dict[str, str] = {}
    for name in raw.get("train", []):
        out[name] = "train"
    for name in raw.get("validation", []):
        out[name] = "val"
    for name in raw.get("test", []):
        out[name] = "test"
    return out


def build_manifest() -> list[dict]:
    sifts = load_sifts_segments(RAW / "SIFTS" / "pdb_chain_uniprot.csv")
    cath = load_cath_domain_boundaries(
        RAW / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    splits = load_splits(RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json")

    manifest: list[dict] = []
    with open(RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl") as handle:
        for line in handle:
            entry = json.loads(line)
            name = entry["name"]
            split = splits.get(name)
            if split is None:
                continue

            resolved = resolve_domain_mapping(name, entry["seq"], sifts, cath)
            if resolved is None:
                continue
            _domain_id, mapped = resolved

            uniprot = None
            ranges: list[tuple[int, int]] | None = None
            for candidate_uniprot, candidate_ranges in mapped:
                structure = resolve_alphafold_structure(candidate_uniprot)
                if structure is None:
                    continue
                residues = load_pdb_residues(structure)
                sequence = crop_sequence(residues, candidate_ranges)
                if sequence is None:
                    continue
                uniprot = candidate_uniprot
                ranges = candidate_ranges
                break

            if uniprot is None or ranges is None:
                continue

            manifest.append(
                {
                    "domain_id": name,
                    "split": split,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": [[start, end] for start, end in ranges],
                }
            )
    return manifest


def main() -> None:
    manifest = build_manifest()
    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with open(out_path, "w") as handle:
        for row in manifest:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Wrote {len(manifest)} entries to {out_path}")


if __name__ == "__main__":
    main()