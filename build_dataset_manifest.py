#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold structures."""

from __future__ import annotations

import csv
import gzip
import json
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"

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

def load_subsample_chains() -> list[str]:
    with (RAW / "subsample.json").open() as f:
        data = json.load(f)
    chains = []
    for split_names in data["names"].values():
        chains.extend(split_names)
    return chains


def load_splits() -> dict[str, str]:
    with (RAW / "ProteinInvBench/data/cath4.2/chain_set_splits.json").open() as f:
        splits = json.load(f)
    mapping: dict[str, str] = {}
    for split, names in splits.items():
        out = "val" if split == "validation" else split
        for name in names:
            mapping[name] = out
    return mapping


def load_sifts() -> dict[tuple[str, str], list[dict[str, str]]]:
    path = RAW / "SIFTS/pdb_chain_uniprot.csv"
    rows: dict[tuple[str, str], list[dict[str, str]]] = {}
    with path.open() as f:
        lines = [line for line in f if not line.startswith("#")]
    for row in csv.DictReader(lines):
        key = (row["PDB"].lower(), row["CHAIN"])
        rows.setdefault(key, []).append(row)
    return rows


def load_cath_domains() -> dict[str, list[tuple[str, list[tuple[int, int]]]]]:
    path = RAW / "CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    by_chain: dict[str, list[tuple[str, list[tuple[int, int]]]]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        domain_id, bounds = line.split("\t")
        segments = []
        for part in bounds.split(","):
            start_s, end_s = part.split("-")
            segments.append((int(start_s), int(end_s)))
        chain_key = domain_id[:5]
        by_chain.setdefault(chain_key, []).append((domain_id, segments))
    for domains in by_chain.values():
        domains.sort(key=lambda x: x[0])
    return by_chain


def pdb_chain_to_cath_key(name: str) -> str:
    pdb, chain = name.split(".", 1)
    return pdb.lower() + chain


def sifts_seqres_coverage(sifts_rows: list[dict[str, str]]) -> set[int]:
    covered: set[int] = set()
    for row in sifts_rows:
        res_beg = int(row["RES_BEG"])
        res_end = int(row["RES_END"])
        covered.update(range(res_beg, res_end + 1))
        pdb_beg_s = row["PDB_BEG"].strip()
        pdb_end_s = row["PDB_END"].strip()
        if pdb_beg_s and pdb_end_s:
            covered.update(range(int(pdb_beg_s), int(pdb_end_s) + 1))
    return covered


def _contiguous_runs(positions: list[int]) -> list[tuple[int, int]]:
    if not positions:
        return []
    runs: list[tuple[int, int]] = []
    run_start = positions[0]
    prev = positions[0]
    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        runs.append((run_start, prev))
        run_start = pos
        prev = pos
    runs.append((run_start, prev))
    return runs


def clip_segments_to_sifts(
    sifts_rows: list[dict[str, str]], segments: list[tuple[int, int]]
) -> list[tuple[int, int]] | None:
    coverage = sifts_seqres_coverage(sifts_rows)
    clipped: list[tuple[int, int]] = []
    for start, end in segments:
        if start > end:
            continue
        positions = [pos for pos in range(start, end + 1) if pos in coverage]
        clipped.extend(_contiguous_runs(positions))
    return clipped or None


def seqres_to_uniprot(sifts_rows: list[dict[str, str]], seqres_pos: int) -> int | None:
    for row in sifts_rows:
        sp_beg = int(row["SP_BEG"])
        sp_end = int(row["SP_END"])
        res_beg = int(row["RES_BEG"])
        res_end = int(row["RES_END"])
        pdb_beg_s = row["PDB_BEG"].strip()
        pdb_end_s = row["PDB_END"].strip()

        if pdb_beg_s and pdb_end_s:
            pdb_beg, pdb_end = int(pdb_beg_s), int(pdb_end_s)
            if pdb_beg <= seqres_pos <= pdb_end:
                return sp_beg + (seqres_pos - pdb_beg)

        if res_beg <= seqres_pos <= res_end:
            return sp_beg + (seqres_pos - res_beg)

    return None


def project_segments_to_uniprot(
    sifts_rows: list[dict[str, str]], segments: list[tuple[int, int]]
) -> list[tuple[int, int]] | None:
    clipped = clip_segments_to_sifts(sifts_rows, segments)
    if not clipped:
        return None
    ranges: list[tuple[int, int]] = []
    for start, end in clipped:
        up_positions = []
        for pos in range(start, end + 1):
            mapped = seqres_to_uniprot(sifts_rows, pos)
            if mapped is None:
                return None
            up_positions.append(mapped)
        if up_positions[0] > up_positions[-1]:
            return None
        ranges.append((up_positions[0], up_positions[-1]))
    return ranges


def alphafold_local_path(uniprot: str) -> Path | None:
    path = RAW / "AlphaFoldDB/v4/swissprot_pdb" / f"AF-{uniprot}-F1-model_v4.pdb.gz"
    if path.exists():
        return path
    api_dir = RAW / "AlphaFoldDB/api"
    matches = sorted(api_dir.glob(f"AF-{uniprot}-*.pdb"))
    if matches:
        return matches[0]
    return None


def fetch_alphafold_pdb(uniprot: str) -> str | None:
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v4.pdb"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "bioverse-experiments/1.0 (dataset build)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            return resp.read().decode()
    except (urllib.error.URLError, TimeoutError):
        return None


def load_alphafold_sequence(uniprot: str, cache: dict[str, dict[int, str]]) -> dict[int, str] | None:
    if uniprot in cache:
        return cache[uniprot]

    local = alphafold_local_path(uniprot)
    if local is not None:
        if local.suffix == ".gz":
            text = gzip.decompress(local.read_bytes()).decode()
        else:
            text = local.read_text()
    else:
        text = fetch_alphafold_pdb(uniprot)
        if text is None:
            return None

    residues: dict[int, str] = {}
    for line in text.splitlines():
        if not line.startswith("ATOM"):
            continue
        resnum = int(line[22:26])
        if resnum in residues:
            continue
        aa = line[17:20].strip()
        residues[resnum] = THREE_TO_ONE.get(aa, "X")
    cache[uniprot] = residues
    return residues


def crop_sequence(residues: dict[int, str], ranges: list[tuple[int, int]]) -> str | None:
    parts: list[str] = []
    for start, end in ranges:
        if start > end:
            return None
        for pos in range(start, end + 1):
            if pos not in residues:
                return None
            parts.append(residues[pos])
    return "".join(parts)


def resolve_domains(
    cath_by_chain: dict[str, list[tuple[str, list[tuple[int, int]]]]], name: str
) -> list[tuple[int, int]] | None:
    key = pdb_chain_to_cath_key(name)
    domains = cath_by_chain.get(key)
    if not domains:
        return None
    segments: list[tuple[int, int]] = []
    for _, domain_segments in domains:
        segments.extend(domain_segments)
    return segments


def build_manifest() -> list[dict]:
    chains = load_subsample_chains()
    splits = load_splits()
    sifts = load_sifts()
    cath_by_chain = load_cath_domains()
    af_cache: dict[str, dict[int, str]] = {}
    records: list[dict] = []

    for name in chains:
        split = splits.get(name)
        if split is None:
            continue

        pdb, chain = name.split(".", 1)
        sifts_rows = sifts.get((pdb.lower(), chain))
        if not sifts_rows:
            continue

        uniprot = sifts_rows[0]["SP_PRIMARY"]
        segments = resolve_domains(cath_by_chain, name)
        if not segments:
            continue

        up_ranges = project_segments_to_uniprot(sifts_rows, segments)
        if not up_ranges:
            continue

        residues = load_alphafold_sequence(uniprot, af_cache)
        if not residues:
            continue

        sequence = crop_sequence(residues, up_ranges)
        if not sequence:
            continue

        records.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": up_ranges,
            }
        )

    return records


def main() -> None:
    records = build_manifest()
    out_path = ROOT / "dataset_manifest.jsonl"
    with out_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()