"""Map ProteinInvBench chains through CATH, SIFTS, and AlphaFold."""

from __future__ import annotations

import csv
import gzip
import json
import threading
from collections import defaultdict
from pathlib import Path
from typing import Iterable, NamedTuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ALPHAFOLD_FILES = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
_thread_local = threading.local()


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


def load_sifts_segments(path: Path) -> dict[tuple[str, str], list[SiftsSegment]]:
    mapping: dict[tuple[str, str], list[SiftsSegment]] = defaultdict(list)
    with open(path, newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
        reader = csv.DictReader(lines)
        for row in reader:
            pdb_id = str(row["PDB"]).upper()
            chain = str(row["CHAIN"])
            uniprot = str(row["SP_PRIMARY"])
            res_beg = _as_int(row.get("RES_BEG"))
            res_end = _as_int(row.get("RES_END"))
            sp_beg = _as_int(row.get("SP_BEG"))
            sp_end = _as_int(row.get("SP_END"))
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


def resolve_invbench_domain_mapping(
    name: str,
    sifts_segments: dict[tuple[str, str], list[SiftsSegment]],
    cath_boundaries: dict[str, list[tuple[int, int]]],
    seq: str | None = None,
) -> list[tuple[str, list[tuple[int, int]]]]:
    pdb_id, chain = parse_invbench_name(name)
    segments = sifts_segments.get((pdb_id, chain), [])
    domain_ids = cath_domains_for_chain(pdb_id, chain, cath_boundaries)
    if not domain_ids:
        return []
    chosen = pick_cath_domain(domain_ids, cath_boundaries, seq)
    if chosen is None:
        return []
    return uniprot_ranges_for_segments(cath_boundaries[chosen], segments)


def build_alphafold_index(
    path: Path, version: str | None = None, fragment: str = "F1"
) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for pdb_path in sorted(path.glob("AF-*")):
        name = pdb_path.name
        if not (name.endswith(".pdb") or name.endswith(".pdb.gz")):
            continue
        if version is not None and f"model_{version}" not in name:
            continue
        if f"-{fragment}-" not in name:
            continue
        accession = name.split("-")[1]
        index.setdefault(accession, pdb_path)
    return index


def _get_opener():
    if not hasattr(_thread_local, "headers"):
        _thread_local.headers = {"User-Agent": "cath-alphafold-manifest/0.1"}
    return _thread_local.headers


def _download(url: str, dest: Path, timeout: float = 60.0) -> bool:
    request = Request(url, headers=_get_opener())
    try:
        with urlopen(request, timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                return False
            dest.write_bytes(response.read())
        return dest.exists() and dest.stat().st_size > 0
    except (HTTPError, URLError, TimeoutError, OSError):
        return False


def _cached_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cached = sorted(cache_dir.glob(f"AF-{uniprot}-*.pdb*"))
    return cached[0] if cached else None


def _direct_alphafold_urls(uniprot: str, fragment: str = "F1") -> list[str]:
    return [
        f"{ALPHAFOLD_FILES}/AF-{uniprot}-{fragment}-model_{version}.pdb"
        for version in ("v6", "v4", "v5")
    ]


def fetch_alphafold_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _cached_structure(uniprot, cache_dir)
    if cached is not None:
        return cached

    for url in _direct_alphafold_urls(uniprot):
        dest = cache_dir / Path(urlparse(url).path).name
        if dest.exists():
            return dest
        if _download(url, dest):
            return dest

    api_url = ALPHAFOLD_API.format(uniprot=uniprot)
    request = Request(api_url, headers=_get_opener())
    try:
        with urlopen(request, timeout=30) as response:
            entries = json.loads(response.read().decode())
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        return None
    if not entries:
        return None
    pdb_url = entries[0].get("pdbUrl")
    if not pdb_url:
        return None
    dest = cache_dir / Path(urlparse(pdb_url).path).name
    if dest.exists():
        return dest
    if _download(pdb_url, dest):
        return dest
    return None


def resolve_alphafold_structure(
    uniprot: str,
    local_index: dict[str, Path],
    api_index: dict[str, Path],
    api_cache_dir: Path,
    use_api: bool = True,
) -> Path | None:
    if uniprot in local_index:
        return local_index[uniprot]
    if uniprot in api_index:
        return api_index[uniprot]
    if not use_api:
        return None
    return fetch_alphafold_structure(uniprot, api_cache_dir)


def choose_alphafold_candidate(
    candidates: list[tuple[str, list[tuple[int, int]]]],
    local_index: dict[str, Path],
    api_index: dict[str, Path],
    api_cache_dir: Path,
    use_api: bool = True,
) -> tuple[str, list[tuple[int, int]], Path] | None:
    for origin_index in (local_index, api_index):
        for uniprot, ranges in candidates:
            path = origin_index.get(uniprot)
            if path is not None:
                return uniprot, ranges, path
    if not use_api:
        return None
    for uniprot, ranges in candidates:
        path = fetch_alphafold_structure(uniprot, api_cache_dir)
        if path is not None:
            return uniprot, ranges, path
    return None


def build_api_index(api_dir: Path) -> dict[str, Path]:
    if not api_dir.is_dir():
        return {}
    return build_alphafold_index(api_dir, version=None)


def open_pdb(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")