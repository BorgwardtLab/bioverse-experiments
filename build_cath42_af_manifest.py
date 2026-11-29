#!/usr/bin/env python3
"""Build dataset_manifest.jsonl from raw ProteinInvBench / CATH / SIFTS / AlphaFold inputs."""

from __future__ import annotations

import csv
import gzip
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"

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
}

AF_V4_URL = "https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.pdb"
AF_V4_GZ_URL = "https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.pdb.gz"


def load_subsample_names() -> set[str]:
    with open(RAW / "subsample.json") as f:
        data = json.load(f)
    names: set[str] = set()
    for chains in data["names"].values():
        names.update(chains)
    return names


def load_splits() -> dict[str, str]:
    with open(RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json") as f:
        split_map = json.load(f)
    out: dict[str, str] = {}
    for split, chains in split_map.items():
        key = "val" if split == "validation" else split
        for name in chains:
            out[name] = key
    return out


def load_sifts() -> dict[str, dict[str, str]]:
    path = RAW / "SIFTS" / "pdb_chain_uniprot.csv"
    table: dict[str, dict[str, str]] = {}
    header: list[str] | None = None
    with open(path, newline="") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("PDB,"):
                header = line.strip().split(",")
                continue
            if header is None:
                continue
            values = line.strip().split(",")
            row = dict(zip(header, values))
            table[f"{row['PDB']}.{row['CHAIN']}"] = row
    return table


def parse_segment_string(bounds: str) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    for part in bounds.split(","):
        start_s, end_s = part.split("-")
        segments.append((int(start_s), int(end_s)))
    return segments


def load_cath_boundaries() -> dict[str, list[tuple[int, int]]]:
    path = RAW / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    domains: dict[str, list[tuple[int, int]]] = {}
    with open(path) as f:
        for line in f:
            dom_id, bounds = line.strip().split("\t")
            domains[dom_id] = parse_segment_string(bounds)
    return domains


def chain_prefix(pib_name: str) -> str:
    pdb, chain = pib_name.split(".", 1)
    return (pdb + chain).lower()


def domains_for_chain(pib_name: str, cath: dict[str, list[tuple[int, int]]]) -> list[tuple[str, list[tuple[int, int]]]]:
    prefix = chain_prefix(pib_name)
    matched = [(dom, segs) for dom, segs in cath.items() if dom.lower().startswith(prefix)]
    return sorted(matched, key=lambda item: item[0])


def _int_or_none(value: str) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def seqres_to_uniprot(row: dict[str, str], seqres_pos: int) -> int | None:
    res_beg = int(row["RES_BEG"])
    res_end = int(row["RES_END"])
    if seqres_pos < res_beg or seqres_pos > res_end:
        return None

    sp_beg = _int_or_none(row["SP_BEG"])
    sp_end = _int_or_none(row["SP_END"])
    pdb_beg = _int_or_none(row["PDB_BEG"])
    pdb_end = _int_or_none(row["PDB_END"])

    if sp_beg is None or sp_end is None:
        return None

    if pdb_beg is not None and pdb_end is not None:
        pdb_pos = seqres_pos + (pdb_beg - res_beg)
        if pdb_pos < pdb_beg or pdb_pos > pdb_end:
            return None
        return sp_beg + (pdb_pos - pdb_beg)

    return sp_beg + (seqres_pos - res_beg)


def merge_ranges(positions: Iterable[int]) -> list[list[int]]:
    if not positions:
        return []
    sorted_pos = sorted(set(positions))
    merged: list[list[int]] = []
    start = end = sorted_pos[0]
    for pos in sorted_pos[1:]:
        if pos == end + 1:
            end = pos
        else:
            merged.append([start, end])
            start = end = pos
    merged.append([start, end])
    return merged


def project_segments_to_uniprot(
    row: dict[str, str], segments: list[tuple[int, int]]
) -> list[list[int]]:
    uniprot_positions: list[int] = []
    for seg_start, seg_end in segments:
        for pos in range(seg_start, seg_end + 1):
            mapped = seqres_to_uniprot(row, pos)
            if mapped is not None:
                uniprot_positions.append(mapped)
    return merge_ranges(uniprot_positions)


def pick_cath_segments(
    _pib_name: str,
    _cath_entry: dict,
    domains: list[tuple[str, list[tuple[int, int]]]],
) -> list[tuple[int, int]] | None:
    if not domains:
        return None
    combined: list[tuple[int, int]] = []
    for _, segs in domains:
        combined.extend(segs)
    return combined


def read_ca_sequence(structure_path: Path) -> str:
    opener = gzip.open if structure_path.suffix == ".gz" else open
    residues: dict[int, str] = {}
    with opener(structure_path, "rt") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            resnum = int(line[22:26].strip())
            resname = line[17:20].strip()
            residues[resnum] = AA3.get(resname, "X")
    return "".join(residues[i] for i in sorted(residues))


def local_structure_path(accession: str) -> Path | None:
    v4 = RAW / "AlphaFoldDB" / "v4" / "swissprot_pdb" / f"AF-{accession}-F1-model_v4.pdb.gz"
    if v4.is_file():
        return v4
    api_dir = RAW / "AlphaFoldDB" / "api"
    if api_dir.is_dir():
        matches = sorted(api_dir.glob(f"AF-{accession}-F*.pdb"))
        if matches:
            return matches[0]
    return None


def fetch_alphafold_structure(accession: str, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for url_tmpl in (AF_V4_GZ_URL, AF_V4_URL):
        url = url_tmpl.format(acc=accession)
        dest = cache_dir / Path(url).name
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        req = urllib.request.Request(url, headers={"User-Agent": "bioverse-experiments/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except urllib.error.HTTPError:
            continue
        dest.write_bytes(data)
        return dest
    return None


def crop_sequence(full_sequence: str, ranges: list[list[int]]) -> str:
    parts: list[str] = []
    for start, end in ranges:
        parts.append(full_sequence[start - 1 : end])
    return "".join(parts)


def load_chain_set(names: set[str]) -> dict[str, dict]:
    path = RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    entries: dict[str, dict] = {}
    with open(path) as f:
        for line in f:
            entry = json.loads(line)
            name = entry["name"]
            if name in names:
                entries[name] = entry
    return entries


def main() -> None:
    names = load_subsample_names()
    splits = load_splits()
    sifts = load_sifts()
    cath = load_cath_boundaries()
    chains = load_chain_set(names)
    fetch_cache = RAW / "AlphaFoldDB" / "api"

    records: list[dict] = []
    for name in sorted(names):
        if name not in chains:
            continue
        split = splits.get(name)
        if split is None:
            continue

        sifts_row = sifts.get(name)
        if sifts_row is None:
            continue

        uniprot = sifts_row["SP_PRIMARY"]
        domains = domains_for_chain(name, cath)
        segments = pick_cath_segments(name, chains[name], domains)
        if not segments:
            continue

        uni_ranges = project_segments_to_uniprot(sifts_row, segments)
        if not uni_ranges:
            continue

        structure = local_structure_path(uniprot)
        if structure is None:
            structure = fetch_alphafold_structure(uniprot, fetch_cache)
        if structure is None:
            continue

        full_seq = read_ca_sequence(structure)
        if not full_seq:
            continue

        max_res = max(end for _, end in uni_ranges)
        if max_res > len(full_seq):
            continue

        cropped = crop_sequence(full_seq, uni_ranges)
        records.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": uniprot,
                "sequence": cropped,
                "ranges": uni_ranges,
            }
        )

    out_path = ROOT / "dataset_manifest.jsonl"
    with open(out_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    print(f"Wrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()