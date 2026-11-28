"""Extract cropped sequences from AlphaFold PDB files."""

from __future__ import annotations

import gzip
from pathlib import Path

AA3_TO_1 = {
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
    "UNK": "X",
    "MSE": "M",
}


def _open_pdb_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt")
    with open(path, "rb") as raw:
        prefix = raw.read(2)
    if prefix == b"\x1f\x8b":
        return gzip.open(path, "rt")
    return open(path, "r")


def load_residue_one_letter(path: Path) -> dict[int, str]:
    """Map UniProt residue numbers to one-letter amino-acid codes (CA rows)."""
    residues: dict[int, str] = {}
    with _open_pdb_text(path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            resname = line[17:20].strip()
            resseq = int(line[22:26].strip())
            residues[resseq] = AA3_TO_1.get(resname, "X")
    return residues


def sequence_for_ranges(
    residues: dict[int, str], ranges: list[tuple[int, int]]
) -> str | None:
    """Concatenate sequence across inclusive UniProt ranges; None if any residue is missing."""
    letters: list[str] = []
    for start, end in ranges:
        for pos in range(start, end + 1):
            if pos not in residues:
                return None
            letters.append(residues[pos])
    if not letters:
        return None
    return "".join(letters)