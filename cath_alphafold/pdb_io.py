"""Read one-letter sequences from AlphaFold PDB files by UniProt residue number."""

from __future__ import annotations

from pathlib import Path

from .id_mapping import open_pdb

THREE_TO_ONE = {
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
    "XAA": "X",
    "UNK": "X",
    "MSE": "M",
}


def read_ca_sequence(path: Path) -> dict[int, str]:
    """Map UniProt residue number to one-letter amino acid (CA atoms only)."""
    residues: dict[int, str] = {}
    with open_pdb(path) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if len(line) < 54:
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            resname = line[17:20].strip()
            try:
                resnum = int(line[22:26].strip())
            except ValueError:
                continue
            aa = THREE_TO_ONE.get(resname)
            if aa is None:
                continue
            residues[resnum] = aa
    return residues


def sequence_for_ranges(
    path: Path, ranges: list[tuple[int, int]]
) -> str | None:
    residues = read_ca_sequence(path)
    if not residues:
        return None
    parts: list[str] = []
    for start, end in ranges:
        for pos in range(int(start), int(end) + 1):
            aa = residues.get(pos)
            if aa is None:
                return None
            parts.append(aa)
    if not parts:
        return None
    return "".join(parts)