from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ALPHAFOLD_FILES = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"

AA3_TO_AA1 = {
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
class SiftsSegment:
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


@dataclass(frozen=True)
class Candidate:
    uniprot: str
    ranges: list[tuple[int, int]]


def parse_invbench_name(name: str) -> tuple[str, str]:
    pdb_id, chain = name.split(".", 1)
    return pdb_id.upper(), chain


def _as_int(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if value in {"", "None", "nan"}:
        return None
    return int(value)


def load_chain_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_split_lookup(path: Path) -> dict[str, str]:
    split_data = json.loads(path.read_text())
    split_lookup: dict[str, str] = {}
    for source, target in (
        ("train", "train"),
        ("validation", "val"),
        ("test", "test"),
    ):
        for name in split_data.get(source, []):
            split_lookup[name] = target
    return split_lookup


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


def load_cath_domain_boundaries(path: Path) -> dict[str, list[tuple[int, int]]]:
    boundaries: dict[str, list[tuple[int, int]]] = {}
    with path.open() as handle:
        for line in handle:
            parsed = parse_cath_boundary_line(line)
            if parsed is not None:
                boundaries[parsed[0]] = parsed[1]
    return boundaries


def cath_domains_for_chain(
    pdb_id: str,
    chain: str,
    boundaries: dict[str, list[tuple[int, int]]],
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


def load_sifts_segments(path: Path) -> dict[tuple[str, str], list[SiftsSegment]]:
    mapping: dict[tuple[str, str], list[SiftsSegment]] = {}
    with path.open() as handle:
        reader = csv.DictReader(line for line in handle if not line.startswith("#"))
        for row in reader:
            res_beg = _as_int(row.get("RES_BEG"))
            res_end = _as_int(row.get("RES_END"))
            sp_beg = _as_int(row.get("SP_BEG"))
            sp_end = _as_int(row.get("SP_END"))
            if None in {res_beg, res_end, sp_beg, sp_end}:
                continue
            key = (str(row["PDB"]).upper(), str(row["CHAIN"]))
            mapping.setdefault(key, []).append(
                SiftsSegment(
                    uniprot=str(row["SP_PRIMARY"]),
                    res_beg=res_beg,
                    res_end=res_end,
                    sp_beg=sp_beg,
                    sp_end=sp_end,
                )
            )
    return mapping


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
    start: int,
    end: int,
    segments: list[SiftsSegment],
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
    seqres_ranges: list[tuple[int, int]],
    segments: list[SiftsSegment],
) -> list[Candidate]:
    by_uniprot: dict[str, list[tuple[int, int]]] = {}
    for start, end in seqres_ranges:
        for uniprot, sp_start, sp_end in map_seqres_range(start, end, segments):
            by_uniprot.setdefault(uniprot, []).append((sp_start, sp_end))
    return [
        Candidate(uniprot=uniprot, ranges=merge_ranges(ranges))
        for uniprot, ranges in by_uniprot.items()
    ]


def build_alphafold_index(
    path: Path,
    version: str = "v4",
    fragment: str = "F1",
) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for suffix in (
        f"-{fragment}-model_{version}.pdb",
        f"-{fragment}-model_{version}.pdb.gz",
    ):
        for pdb_path in sorted(path.glob(f"AF-*{suffix}")):
            accession = pdb_path.name.split("-")[1]
            index.setdefault(accession, pdb_path)
    return index


def build_cached_alphafold_index(path: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for pdb_path in sorted(path.glob("AF-*-F1-model_*.pdb*")):
        accession = pdb_path.name.split("-")[1]
        index.setdefault(accession, pdb_path)
    return index


def _cached_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cached = sorted(cache_dir.glob(f"AF-{uniprot}-*.pdb*"))
    return cached[0] if cached else None


def _direct_alphafold_urls(uniprot: str, fragment: str = "F1") -> list[str]:
    return [
        f"{ALPHAFOLD_FILES}/AF-{uniprot}-{fragment}-model_{version}.pdb"
        for version in ("v6", "v4", "v5")
    ]


def _http_get(url: str, timeout: int = 60) -> bytes | None:
    request = Request(url, headers={"User-Agent": "proteininvbench-afcath/0.1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                return None
            return response.read()
    except (HTTPError, URLError, TimeoutError):
        return None


def fetch_alphafold_structure(uniprot: str, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _cached_structure(uniprot, cache_dir)
    if cached is not None:
        return cached

    for url in _direct_alphafold_urls(uniprot):
        payload = _http_get(url, timeout=60)
        if not payload:
            continue
        dest = cache_dir / Path(urlparse(url).path).name
        dest.write_bytes(payload)
        return dest

    payload = _http_get(ALPHAFOLD_API.format(uniprot=uniprot), timeout=30)
    if not payload:
        return None
    entries = json.loads(payload.decode("utf-8"))
    if not entries:
        return None
    pdb_url = entries[0].get("pdbUrl")
    if not pdb_url:
        return None
    pdb_bytes = _http_get(pdb_url, timeout=60)
    if not pdb_bytes:
        return None
    suffix = Path(urlparse(pdb_url).path).suffix or ".pdb"
    dest = cache_dir / f"AF-{uniprot}-F1-model_api{suffix}"
    dest.write_bytes(pdb_bytes)
    return dest


def parse_pdb_residues(path: Path) -> tuple[list[int], list[str]]:
    residue_numbers: list[int] = []
    sequence: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    with path.open("rb") as probe:
        magic = probe.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            chain_id = line[21].strip()
            residue_number = int(line[22:26])
            insertion_code = line[26].strip()
            key = (chain_id, residue_number, insertion_code)
            if key in seen:
                continue
            seen.add(key)
            residue_name = line[17:20].strip().upper()
            residue_numbers.append(residue_number)
            sequence.append(AA3_TO_AA1.get(residue_name, "X"))
    return residue_numbers, sequence


def compress_numbers(residue_numbers: list[int]) -> list[tuple[int, int]]:
    if not residue_numbers:
        return []
    ranges: list[tuple[int, int]] = []
    start = end = residue_numbers[0]
    for number in residue_numbers[1:]:
        if number == end + 1:
            end = number
            continue
        ranges.append((start, end))
        start = end = number
    ranges.append((start, end))
    return ranges


def crop_sequence_and_ranges(
    residue_numbers: list[int],
    sequence: list[str],
    target_ranges: list[tuple[int, int]],
) -> tuple[str, list[tuple[int, int]]] | None:
    kept_numbers: list[int] = []
    kept_residues: list[str] = []
    for number, residue in zip(residue_numbers, sequence):
        if any(start <= number <= end for start, end in target_ranges):
            kept_numbers.append(number)
            kept_residues.append(residue)
    if not kept_numbers:
        return None
    return "".join(kept_residues), compress_numbers(kept_numbers)


def choose_candidate(
    candidates: list[Candidate],
    local_index: dict[str, Path],
    api_index: dict[str, Path],
    api_cache_dir: Path,
    allow_live_fetch: bool,
) -> tuple[str, list[tuple[int, int]], Path] | None:
    for candidate in candidates:
        path = local_index.get(candidate.uniprot)
        if path is not None:
            return candidate.uniprot, candidate.ranges, path
    for candidate in candidates:
        path = api_index.get(candidate.uniprot)
        if path is None and allow_live_fetch:
            path = fetch_alphafold_structure(candidate.uniprot, api_cache_dir)
            if path is not None:
                api_index[candidate.uniprot] = path
        if path is not None:
            return candidate.uniprot, candidate.ranges, path
    return None


def build_manifest(
    repo_root: Path,
    allow_live_fetch: bool = True,
) -> tuple[list[dict], dict[str, list[str]]]:
    raw_root = repo_root / "raw"
    chain_rows = load_chain_rows(
        raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    )
    split_lookup = load_split_lookup(
        raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
    )
    sifts_segments = load_sifts_segments(raw_root / "SIFTS" / "pdb_chain_uniprot.csv")
    cath_boundaries = load_cath_domain_boundaries(
        raw_root
        / "CATH"
        / "v4_2_0"
        / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    local_index = build_alphafold_index(
        raw_root / "AlphaFoldDB" / "v4" / "swissprot_pdb",
        version="v4",
    )
    api_cache_dir = raw_root / "AlphaFoldDB" / "api"
    api_index = build_cached_alphafold_index(api_cache_dir)
    pdb_cache: dict[Path, tuple[list[int], list[str]]] = {}

    manifest_rows: list[dict] = []
    skipped = {"no_domain": [], "no_uniprot": [], "no_alphafold": [], "empty_crop": []}

    for row in chain_rows:
        name = row["name"]
        split = split_lookup.get(name)
        if split is None:
            continue

        pdb_id, chain = parse_invbench_name(name)
        domain_ids = cath_domains_for_chain(pdb_id, chain, cath_boundaries)
        chosen_domain = pick_cath_domain(domain_ids, cath_boundaries, row.get("seq"))
        if chosen_domain is None:
            skipped["no_domain"].append(name)
            continue

        candidates = uniprot_ranges_for_segments(
            cath_boundaries[chosen_domain],
            sifts_segments.get((pdb_id, chain), []),
        )
        if not candidates:
            skipped["no_uniprot"].append(name)
            continue

        chosen = choose_candidate(
            candidates=candidates,
            local_index=local_index,
            api_index=api_index,
            api_cache_dir=api_cache_dir,
            allow_live_fetch=allow_live_fetch,
        )
        if chosen is None:
            skipped["no_alphafold"].append(name)
            continue

        uniprot, target_ranges, pdb_path = chosen
        if pdb_path not in pdb_cache:
            pdb_cache[pdb_path] = parse_pdb_residues(pdb_path)
        residue_numbers, sequence = pdb_cache[pdb_path]
        cropped = crop_sequence_and_ranges(residue_numbers, sequence, target_ranges)
        if cropped is None:
            skipped["empty_crop"].append(name)
            continue
        cropped_sequence, actual_ranges = cropped
        manifest_rows.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": uniprot,
                "sequence": cropped_sequence,
                "ranges": [[start, end] for start, end in actual_ranges],
            }
        )

    return manifest_rows, skipped


def write_manifest(
    repo_root: Path,
    output_path: Path | None = None,
    allow_live_fetch: bool = True,
) -> tuple[Path, list[dict], dict[str, list[str]]]:
    output_path = output_path or (repo_root / "dataset_manifest.jsonl")
    rows, skipped = build_manifest(repo_root, allow_live_fetch=allow_live_fetch)
    with output_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return output_path, rows, skipped
