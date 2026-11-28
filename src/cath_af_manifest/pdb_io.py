"""A minimal, dependency-free parser for the small slice of the PDB format
that AlphaFold model files use: single-model, single-chain, no alternate
locations, no insertion codes.

Biopython/biotite are not available in this environment, and the task asks
to use only the scientific Python stack that is already installed, so we
parse the fixed-width ``ATOM`` record columns directly (PDB format columns
are 1-indexed in the spec; the slices below use the equivalent 0-indexed
Python ranges).
"""

from __future__ import annotations

import gzip
from pathlib import Path

#: Standard three-letter to one-letter amino acid code table, plus a handful
#: of common modified-residue codes that still have an unambiguous parent
#: amino acid (AlphaFold models are not expected to contain these, but real
#: PDB-derived files sometimes do).
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O", "UNK": "X",
}


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def read_residues_by_number(path: Path) -> dict[int, str]:
    """Read a PDB file's CA atoms into ``{author_resnum: one_letter_code}``.

    For AlphaFold models the author residue number is the UniProt residue
    number. Only the first model (if a file somehow contained more than
    one) and the first alternate location per residue are kept.
    """
    residues: dict[int, str] = {}
    with _open_text(path) as fh:
        for line in fh:
            record = line[0:6]
            if record not in ("ATOM  ", "HETATM"):
                if record == "ENDMDL":
                    break
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            alt_loc = line[16]
            if alt_loc not in (" ", "A"):
                continue
            resnum_str = line[22:26].strip()
            if not resnum_str:
                continue
            resnum = int(resnum_str)
            if resnum in residues:
                continue
            resname = line[17:20].strip()
            residues[resnum] = THREE_TO_ONE.get(resname, "X")
    return residues
