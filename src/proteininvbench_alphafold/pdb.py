from __future__ import annotations

import gzip
from pathlib import Path
from typing import BinaryIO, TextIO

from proteininvbench_alphafold.residues import three_to_one


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def uniprot_sequence_from_pdb(path: Path) -> dict[int, str]:
    """Return one-letter sequence indexed by AlphaFold / UniProt residue number."""
    residues: dict[int, str] = {}
    with _open_text(path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            resname = line[17:20].strip()
            resnum = int(line[22:26].strip())
            residues[resnum] = three_to_one(resname)
    return residues


def crop_sequence(residues: dict[int, str], ranges: list[tuple[int, int]]) -> tuple[str, list[tuple[int, int]]]:
    parts: list[str] = []
    out_ranges: list[tuple[int, int]] = []
    for lo, hi in ranges:
        segment: list[str] = []
        for pos in range(lo, hi + 1):
            if pos not in residues:
                return "", []
            segment.append(residues[pos])
        if not segment:
            return "", []
        parts.append("".join(segment))
        out_ranges.append((lo, hi))
    return "".join(parts), out_ranges