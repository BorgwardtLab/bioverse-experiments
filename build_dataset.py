#!/usr/bin/env python3
"""Recreate ProteinInvBench CATH 4.2 on AlphaFold structures for the raw subsample."""

from __future__ import annotations

import gzip
import json
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RAW = REPO_ROOT / "raw"

AA3TO1 = {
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


def parse_pdb_sequence(pdb_text: str) -> str | None:
    residue_by_index: dict[int, str] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        resname = line[17:20].strip()
        resseq = int(line[22:26])
        if resseq in residue_by_index:
            continue
        residue_by_index[resseq] = AA3TO1.get(resname, "X")
    if not residue_by_index:
        return None
    max_index = max(residue_by_index)
    return "".join(residue_by_index.get(i, "X") for i in range(1, max_index + 1))


def load_sifts_segments(path: Path) -> dict[tuple[str, str], list[dict]]:
    mapping: dict[tuple[str, str], list[dict]] = {}
    header: list[str] | None = None
    with path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            if line.startswith("PDB"):
                header = line.strip().split(",")
                continue
            if not header:
                continue
            parts = [part.strip() for part in line.strip().split(",")]
            row = dict(zip(header, parts))
            key = (row["PDB"].lower(), row["CHAIN"])
            mapping.setdefault(key, []).append(
                {
                    "res_beg": int(row["RES_BEG"]),
                    "res_end": int(row["RES_END"]),
                    "sp": row["SP_PRIMARY"],
                    "sp_beg": int(row["SP_BEG"]),
                    "sp_end": int(row["SP_END"]),
                }
            )
    return mapping


def load_cath_domains(path: Path) -> dict[str, list[str]]:
    domains: dict[str, list[str]] = {}
    with path.open() as handle:
        for line in handle:
            domain_id, bounds = line.strip().split("\t")
            chain_name = f"{domain_id[:4].lower()}.{domain_id[4]}"
            domains.setdefault(chain_name, []).append(bounds)
    return domains


def parse_boundary_ranges(bounds: str) -> list[tuple[int, int]]:
    return [tuple(map(int, part.split("-"))) for part in bounds.split(",")]


def collect_seqres_ranges(domain_bounds: list[str]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for bounds in domain_bounds:
        ranges.extend(parse_boundary_ranges(bounds))
    return sorted(ranges)


def map_seqres_position(position: int, segments: list[dict]) -> int | None:
    for segment in segments:
        if segment["res_beg"] <= position <= segment["res_end"]:
            return segment["sp_beg"] + (position - segment["res_beg"])
    return None


def project_to_uniprot(
    seqres_ranges: list[tuple[int, int]], segments: list[dict]
) -> tuple[str, list[list[int]]] | tuple[None, None]:
    uniprot_ids = {segment["sp"] for segment in segments}
    if len(uniprot_ids) != 1:
        return None, None

    uniprot = segments[0]["sp"]
    map_min = min(segment["res_beg"] for segment in segments)
    map_max = max(segment["res_end"] for segment in segments)

    uniprot_ranges: list[list[int]] = []
    for start, end in seqres_ranges:
        clip_start = max(start, map_min)
        clip_end = min(end, map_max)
        if clip_start > clip_end:
            return None, None

        mapped: list[int] = []
        for position in range(clip_start, clip_end + 1):
            uniprot_pos = map_seqres_position(position, segments)
            if uniprot_pos is None:
                return None, None
            mapped.append(uniprot_pos)
        uniprot_ranges.append([mapped[0], mapped[-1]])

    return uniprot, uniprot_ranges


def load_alphafold_sequence(uniprot: str, cache: dict[str, str | None]) -> str | None:
    if uniprot in cache:
        return cache[uniprot]

    local_v4 = RAW / "AlphaFoldDB/v4/swissprot_pdb" / f"AF-{uniprot}-F1-model_v4.pdb.gz"
    if local_v4.is_file():
        text = gzip.open(local_v4, "rt").read()
        sequence = parse_pdb_sequence(text)
        cache[uniprot] = sequence
        return sequence

    api_dir = RAW / "AlphaFoldDB/api"
    for path in api_dir.glob(f"AF-{uniprot}-*.pdb"):
        sequence = parse_pdb_sequence(path.read_text())
        cache[uniprot] = sequence
        return sequence

    for version in ("v4", "v6"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_{version}.pdb"
        request = urllib.request.Request(url, headers={"User-Agent": "BioverseExperiments/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                text = response.read().decode()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            continue
        sequence = parse_pdb_sequence(text)
        if sequence:
            cache[uniprot] = sequence
            return sequence

    cache[uniprot] = None
    return None


def crop_sequence(sequence: str, ranges: list[list[int]]) -> str:
    return "".join(sequence[start - 1 : end] for start, end in ranges)


def load_splits(path: Path) -> dict[str, str]:
    with path.open() as handle:
        raw = json.load(handle)
    mapping: dict[str, str] = {}
    for split_name, names in raw.items():
        normalized = "val" if split_name == "validation" else split_name
        for name in names:
            mapping[name] = normalized
    return mapping


def build_manifest() -> list[dict]:
    chain_set_path = RAW / "ProteinInvBench/data/cath4.2/chain_set.jsonl"
    splits_path = RAW / "ProteinInvBench/data/cath4.2/chain_set_splits.json"
    sifts_path = RAW / "SIFTS/pdb_chain_uniprot.csv"
    cath_path = RAW / "CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"

    splits = load_splits(splits_path)
    sifts = load_sifts_segments(sifts_path)
    cath = load_cath_domains(cath_path)
    af_cache: dict[str, str | None] = {}

    records: list[dict] = []
    with chain_set_path.open() as handle:
        for line in handle:
            entry = json.loads(line)
            domain_id = entry["name"]
            pdb_id, chain_id = domain_id.split(".")

            if domain_id not in cath:
                continue
            segments = sifts.get((pdb_id, chain_id))
            if not segments:
                continue

            seqres_ranges = collect_seqres_ranges(cath[domain_id])
            uniprot, uniprot_ranges = project_to_uniprot(seqres_ranges, segments)
            if uniprot is None or uniprot_ranges is None:
                continue

            af_sequence = load_alphafold_sequence(uniprot, af_cache)
            if not af_sequence:
                continue

            if any(start < 1 or end > len(af_sequence) for start, end in uniprot_ranges):
                continue

            cropped = crop_sequence(af_sequence, uniprot_ranges)
            if not cropped or "X" in cropped:
                continue

            records.append(
                {
                    "domain_id": domain_id,
                    "split": splits.get(domain_id, "train"),
                    "uniprot": uniprot,
                    "sequence": cropped,
                    "ranges": uniprot_ranges,
                }
            )

    return records


def main() -> None:
    records = build_manifest()
    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with out_path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"Wrote {len(records)} entries to {out_path}")


if __name__ == "__main__":
    main()