"""Minimal, dependency-free PDB ATOM record parser.

We only need the amino-acid identity at each residue number of a
single-chain AlphaFold model, so a small, fixed-width-column parser is
enough and keeps this package free of a Biopython dependency.
"""

from __future__ import annotations

from typing import Dict

_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Non-canonical residues that occasionally show up in PDB files.
    "MSE": "M", "SEC": "U", "PYL": "O", "UNK": "X",
}


def three_to_one(res_name: str) -> str:
    return _THREE_TO_ONE.get(res_name.strip().upper(), "X")


def parse_ca_residues(pdb_text: str, chain_id: str = "A") -> Dict[int, str]:
    """Return ``{residue_number: one_letter_code}`` from CA ATOM records.

    AlphaFold models are single-model, single-chain structures with no
    alternate locations, so taking one CA atom per residue number is
    sufficient to recover the modeled sequence.
    """
    residues: Dict[int, str] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        line_chain_id = line[21].strip()
        if line_chain_id != chain_id:
            continue
        res_name = line[17:20].strip()
        res_seq_field = line[22:26].strip()
        if not res_seq_field:
            continue
        try:
            res_seq = int(res_seq_field)
        except ValueError:
            continue
        residues[res_seq] = three_to_one(res_name)
    return residues
