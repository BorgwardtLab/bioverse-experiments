"""SIFTS PDB chain to UniProt mapping."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SiftsRow:
    pdb: str
    chain: str
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int


def load_sifts(path: Path) -> dict[str, SiftsRow]:
    """Load pdb.chain -> primary UniProt mapping from SIFTS CSV."""
    out: dict[str, SiftsRow] = {}
    with path.open(newline="") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            row = next(csv.reader([line]))
            if row[0] == "PDB":
                continue
            pdb, chain, uniprot = row[0].lower(), row[1], row[2]
            res_beg, res_end = int(row[3]), int(row[4])
            sp_beg = int(row[7]) if row[7] else 0
            sp_end = int(row[8]) if row[8] else 0
            key = f"{pdb}.{chain}"
            out[key] = SiftsRow(
                pdb=pdb,
                chain=chain,
                uniprot=uniprot,
                res_beg=res_beg,
                res_end=res_end,
                sp_beg=sp_beg,
                sp_end=sp_end,
            )
    return out


def seqres_to_uniprot(residue: int, row: SiftsRow) -> int | None:
    """Map one PDB SEQRES index to UniProt residue number."""
    if residue < row.res_beg or residue > row.res_end:
        return None
    if not row.sp_beg or not row.sp_end:
        return None
    return row.sp_beg + (residue - row.res_beg)