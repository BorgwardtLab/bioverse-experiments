"""Map ProteinInvBench chains to CATH domains and UniProt ranges via SIFTS."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from io import StringIO
from pathlib import Path
from typing import Iterable, NamedTuple
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ALPHAFOLD_FILES = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
THREE_TO_ONE = {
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


def _as_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() in ("", "None", "nan"):
        return None
    return int(value)


def load_sifts_segments(
    path: Path,
) -> dict[tuple[str, str], list[SiftsSegment]]:
    text = path.read_text()
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    reader = csv.DictReader(StringIO("\n".join(lines)))
    mapping: dict[tuple[str, str], list[SiftsSegment]] = defaultdict(list)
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


def load_cath_domain_boundaries(
    path: Path,
) -> dict[str, list[tuple[int, int]]]:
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
    mapped: list[tuple[str, list[tuple[int, int]]]] = []
    seen: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    for uniprot, ranges in uniprot_ranges_for_segments(
        cath_boundaries[chosen], segments
    ):
        key = (uniprot, tuple(ranges))
        if key in seen:
            continue
        seen.add(key)
        mapped.append((uniprot, ranges))
    return mapped


def build_alphafold_index(path: Path, version: str = "v4", fragment: str = "F1") -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not path.exists():
        return index
    for suffix in (
        f"-{fragment}-model_{version}.pdb",
        f"-{fragment}-model_{version}.pdb.gz",
    ):
        for pdb_path in path.glob(f"AF-*{suffix}"):
            accession = pdb_path.name.split("-")[1]
            index.setdefault(accession, pdb_path)
    for pdb_path in path.glob("AF-*-model_*.pdb*"):
        if pdb_path.suffix == ".gz" or pdb_path.suffix == ".pdb":
            accession = pdb_path.name.split("-")[1]
            index.setdefault(accession, pdb_path)
    return index


def _cached_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cached = sorted(cache_dir.glob(f"AF-{uniprot}-*.pdb*"))
    return cached[0] if cached else None


def _http_get(url: str, timeout: int = 60) -> bytes | None:
    request = Request(url, headers={"User-Agent": "cath-afbench/0.1"})
    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return None
            return response.read()
    except OSError:
        return None


def _write_structure_bytes(content: bytes, dest: Path) -> bool:
    if not content:
        return False
    if content[:2] == b"\x1f\x8b":
        dest = dest.with_suffix(dest.suffix + ".gz") if dest.suffix == ".pdb" else dest
        dest.write_bytes(content)
        return dest.exists()
    if content.lstrip().startswith(b"HEADER"):
        dest.write_bytes(content)
        return dest.exists()
    return False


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
        content = _http_get(url)
        if content and _write_structure_bytes(content, dest):
            return dest

    response = _http_get(ALPHAFOLD_API.format(uniprot=uniprot), timeout=30)
    if not response:
        return None
    entries = json.loads(response.decode())
    if not entries:
        return None
    pdb_url = entries[0].get("pdbUrl")
    if not pdb_url:
        return None
    dest = cache_dir / Path(urlparse(pdb_url).path).name
    if dest.exists():
        return dest
    content = _http_get(pdb_url)
    if content and _write_structure_bytes(content, dest):
        return dest
    return None


def resolve_alphafold_structure(
    uniprot: str,
    local_index: dict[str, Path],
    api_cache_dir: Path,
    api_index: dict[str, Path] | None = None,
    use_api: bool = True,
) -> Path | None:
    if uniprot in local_index:
        return local_index[uniprot]
    if api_index is not None and uniprot in api_index:
        return api_index[uniprot]
    cached = _cached_structure(uniprot, api_cache_dir)
    if cached is not None:
        return cached
    if not use_api:
        return None
    return fetch_alphafold_structure(uniprot, api_cache_dir)


def _is_gzip(path: Path) -> bool:
    if path.suffix == ".gz" or path.name.endswith(".pdb.gz"):
        return True
    with open(path, "rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def _open_structure(path: Path):
    if _is_gzip(path):
        return gzip.open(path, "rt")
    return open(path, encoding="utf-8", errors="replace")


def residue_sequences(path: Path) -> dict[int, str]:
    """Return UniProt residue number to one-letter amino acid from PDB/mmCIF ATOM records."""
    sequences: dict[int, str] = {}
    opener = _open_structure(path)
    with opener as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            res_name = line[17:20].strip()
            res_num = int(line[22:26].strip())
            sequences[res_num] = THREE_TO_ONE.get(res_name, "X")
    return sequences


def crop_sequence(residues: dict[int, str], ranges: list[tuple[int, int]]) -> str | None:
    if not ranges:
        return None
    letters: list[str] = []
    for start, end in ranges:
        for position in range(start, end + 1):
            aa = residues.get(position)
            if aa is None:
                return None
            letters.append(aa)
    if not letters:
        return None
    return "".join(letters)