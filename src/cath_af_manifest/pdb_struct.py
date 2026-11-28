"""Minimal PDB-format reader for AlphaFold model files.

AlphaFold structures are single-model, single-chain predictions for a full
UniProt sequence, numbered 1..N with no gaps. The ``SEQRES`` records alone
are therefore enough to recover the UniProt-numbered sequence without
touching the coordinate records at all.
"""

from __future__ import annotations

_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Residues AlphaFold models occasionally emit for non-standard inputs.
    "MSE": "M", "SEC": "U", "PYL": "O",
}


class PdbParseError(ValueError):
    pass


def three_to_one(residue_name: str) -> str:
    try:
        return _THREE_TO_ONE[residue_name]
    except KeyError as exc:
        raise PdbParseError(f"Unknown residue name {residue_name!r}") from exc


def parse_seqres_sequence(pdb_text: str) -> str:
    """Return the 1-indexed sequence encoded by a PDB file's SEQRES records."""

    residues: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith("SEQRES"):
            continue
        # Columns 20-70 (1-based) hold up to 13 three-letter residue names.
        residues.extend(line[19:].split())

    if not residues:
        raise PdbParseError("No SEQRES records found in PDB file")

    return "".join(three_to_one(name) for name in residues)
