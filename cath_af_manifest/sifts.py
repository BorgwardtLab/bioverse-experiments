"""Project SEQRES residue numbers onto UniProt residue numbers via SIFTS."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SiftsSegment:
    """One row of ``pdb_chain_uniprot.csv``.

    ``res_beg``/``res_end`` are SEQRES (sequential, gap-free) residue
    numbers -- the same numbering CATH's "seqreschopping" domain
    boundaries use. ``sp_beg``/``sp_end`` are the corresponding UniProt
    residue numbers. SIFTS guarantees a 1:1, offset-only correspondence
    within a segment (``res_end - res_beg == sp_end - sp_beg``).
    """

    sp_primary: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int

    def covers(self, seqres_pos: int) -> bool:
        return self.res_beg <= seqres_pos <= self.res_end

    def to_uniprot(self, seqres_pos: int) -> int:
        offset = self.sp_beg - self.res_beg
        return seqres_pos + offset

    @property
    def is_linear(self) -> bool:
        return (self.res_end - self.res_beg) == (self.sp_end - self.sp_beg)


class SiftsMapping:
    """Index of SIFTS PDB-chain -> UniProt segments, keyed by (pdb_id, chain)."""

    def __init__(self, segments_by_chain: Dict[Tuple[str, str], List[SiftsSegment]]):
        self._segments_by_chain = segments_by_chain

    @classmethod
    def load(cls, sifts_csv_path: Path) -> "SiftsMapping":
        segments_by_chain: Dict[Tuple[str, str], List[SiftsSegment]] = defaultdict(list)
        with open(sifts_csv_path, "r", encoding="utf-8", newline="") as fh:
            lines = [line for line in fh if not line.startswith("#")]
        reader = csv.DictReader(lines)
        for row in reader:
            res_beg = _to_int(row["RES_BEG"])
            res_end = _to_int(row["RES_END"])
            sp_beg = _to_int(row["SP_BEG"])
            sp_end = _to_int(row["SP_END"])
            if None in (res_beg, res_end, sp_beg, sp_end):
                # No usable SEQRES<->UniProt correspondence on this row.
                continue
            key = (row["PDB"], row["CHAIN"])
            segments_by_chain[key].append(
                SiftsSegment(
                    sp_primary=row["SP_PRIMARY"],
                    res_beg=res_beg,
                    res_end=res_end,
                    sp_beg=sp_beg,
                    sp_end=sp_end,
                )
            )
        return cls(dict(segments_by_chain))

    def segments_for_chain(self, pdb_id: str, chain_id: str) -> List[SiftsSegment]:
        return self._segments_by_chain.get((pdb_id, chain_id), [])


def _to_int(value: str) -> Optional[int]:
    value = (value or "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None
