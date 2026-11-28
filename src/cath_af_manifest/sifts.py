"""Parsing of the SIFTS PDB-chain-to-UniProt residue-level mapping.

``pdb_chain_uniprot.csv`` has two header lines (a provenance comment and the
column names) followed by one row per PDB-chain-to-UniProt segment::

    PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END
    1a22,A,P01241,1,191,1,191,27,217

``RES_BEG``/``RES_END`` are 1-based SEQRES (author sequence) positions --
the same numbering basis as the CATH domain boundaries -- and
``SP_BEG``/``SP_END`` are the corresponding UniProt residue numbers. The
mapping between the two is a simple offset within a segment: a chain may be
covered by several segments (e.g. around indels), each with its own offset.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_EXPECTED_HEADER = [
    "PDB",
    "CHAIN",
    "SP_PRIMARY",
    "RES_BEG",
    "RES_END",
    "PDB_BEG",
    "PDB_END",
    "SP_BEG",
    "SP_END",
]


@dataclass(frozen=True)
class SiftsSegment:
    accession: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int

    def covers(self, seqres_pos: int) -> bool:
        return self.res_beg <= seqres_pos <= self.res_end

    def to_uniprot(self, seqres_pos: int) -> int:
        if not self.covers(seqres_pos):
            raise ValueError(
                f"SEQRES position {seqres_pos} is outside segment "
                f"[{self.res_beg}, {self.res_end}]"
            )
        return seqres_pos - self.res_beg + self.sp_beg


@dataclass(frozen=True)
class SiftsMapping:
    """Every SIFTS segment known for a single PDB chain."""

    segments: List[SiftsSegment]

    @property
    def accessions(self) -> List[str]:
        seen: List[str] = []
        for segment in self.segments:
            if segment.accession not in seen:
                seen.append(segment.accession)
        return seen

    def primary_accession(self) -> Optional[str]:
        """The UniProt accession covering the most SEQRES positions.

        Almost every chain maps to a single accession via a single segment;
        this breaks ties deterministically when a chain is chimeric.
        """

        if not self.segments:
            return None
        coverage: Dict[str, int] = defaultdict(int)
        for segment in self.segments:
            coverage[segment.accession] += segment.res_end - segment.res_beg + 1
        return max(sorted(coverage), key=lambda acc: coverage[acc])

    def segments_for_accession(self, accession: str) -> List[SiftsSegment]:
        return [s for s in self.segments if s.accession == accession]

    def to_uniprot(self, seqres_pos: int, accession: str) -> Optional[int]:
        for segment in self.segments_for_accession(accession):
            if segment.covers(seqres_pos):
                return segment.to_uniprot(seqres_pos)
        return None


def load_sifts_mapping(path: Path) -> Dict[Tuple[str, str], SiftsMapping]:
    mapping: Dict[Tuple[str, str], List[SiftsSegment]] = defaultdict(list)

    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)  # provenance / release-date comment line
        header = next(reader)
        if header != _EXPECTED_HEADER:
            raise ValueError(f"Unexpected SIFTS header: {header!r}")

        for row in reader:
            if not row:
                continue
            pdb_id, chain_id, accession, res_beg, res_end, _pdb_beg, _pdb_end, sp_beg, sp_end = row
            segment = SiftsSegment(
                accession=accession,
                res_beg=int(res_beg),
                res_end=int(res_end),
                sp_beg=int(sp_beg),
                sp_end=int(sp_end),
            )
            mapping[(pdb_id.lower(), chain_id)].append(segment)

    return {key: SiftsMapping(segments=segments) for key, segments in mapping.items()}
