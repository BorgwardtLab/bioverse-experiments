from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SiftsMapping:
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


def parse_chain_name(name: str) -> tuple[str, str]:
    pdb_id, chain_id = name.split(".", 1)
    return pdb_id.lower(), chain_id


def load_splits(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    split_by_chain: dict[str, str] = {}
    for split, chains in raw.items():
        out = "val" if split == "validation" else split
        for chain in chains:
            split_by_chain[chain] = out
    return split_by_chain


def iter_chain_set(path: Path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_sifts(path: Path) -> dict[str, SiftsMapping]:
    mapping: dict[str, SiftsMapping] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or line.startswith("PDB"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            key = f"{parts[0]}.{parts[1]}"
            mapping[key] = SiftsMapping(
                uniprot=parts[2],
                res_beg=int(parts[3]),
                res_end=int(parts[4]),
                sp_beg=int(parts[7]),
                sp_end=int(parts[8]),
            )
    return mapping


def load_cath_seqres_domains(path: Path) -> dict[str, list[tuple[int, int]]]:
    """All CATH 4.2 SEQRES segment ranges for each PDB chain, domains in sorted order."""
    by_chain: dict[str, list[tuple[str, list[tuple[int, int]]]]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, bound_text = line.split("\t", 1)
            pdb_id = domain_id[:4].lower()
            chain_id = domain_id[4]
            key = f"{pdb_id}.{chain_id}"
            segments = []
            for piece in bound_text.split(","):
                start, end = piece.split("-")
                segments.append((int(start), int(end)))
            by_chain.setdefault(key, []).append((domain_id, segments))

    merged: dict[str, list[tuple[int, int]]] = {}
    for key, domains in by_chain.items():
        domains_sorted = sorted(domains, key=lambda x: x[0])
        segments: list[tuple[int, int]] = []
        for _, segs in domains_sorted:
            segments.extend(segs)
        merged[key] = segments
    return merged


def seqres_to_uniprot_ranges(
    seqres_ranges: list[tuple[int, int]], sifts: SiftsMapping
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for lo, hi in seqres_ranges:
        clip_lo = max(lo, sifts.res_beg)
        clip_hi = min(hi, sifts.res_end)
        if clip_lo > clip_hi:
            continue
        up_lo = sifts.sp_beg + (clip_lo - sifts.res_beg)
        up_hi = sifts.sp_beg + (clip_hi - sifts.res_beg)
        out.append((up_lo, up_hi))
    return out