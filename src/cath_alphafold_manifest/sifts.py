from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SiftsSegment:
    res_beg: int
    res_end: int
    pdb_beg: int | None
    pdb_end: int | None
    sp_beg: int
    sp_end: int
    uniprot: str


def _parse_int(field: str) -> int | None:
    field = field.strip()
    if not field:
        return None
    return int(field)


def load_sifts(path: Path) -> dict[tuple[str, str], list[SiftsSegment]]:
    """Index SIFTS pdb–UniProt segments by ``(pdb_id, chain_id)``."""
    table: dict[tuple[str, str], list[SiftsSegment]] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pdb = row["PDB"].strip().lower()
            chain = row["CHAIN"].strip()
            seg = SiftsSegment(
                res_beg=int(row["RES_BEG"]),
                res_end=int(row["RES_END"]),
                pdb_beg=_parse_int(row["PDB_BEG"]),
                pdb_end=_parse_int(row["PDB_END"]),
                sp_beg=int(row["SP_BEG"]),
                sp_end=int(row["SP_END"]),
                uniprot=row["SP_PRIMARY"].strip(),
            )
            table.setdefault((pdb, chain), []).append(seg)
    return table


def seqres_to_uniprot(
    seqres_pos: int, segments: list[SiftsSegment]
) -> int | None:
    """
    Project a SEQRES index onto UniProt using SIFTS polymer alignment.

    SEQRES positions align with the RES_BEG…RES_END span when author numbering
    is absent; otherwise PDB_BEG anchors the offset within the mapped segment.
    """
    for seg in segments:
        if seg.res_beg <= seqres_pos <= seg.res_end:
            if seg.pdb_beg is not None:
                offset = seqres_pos - seg.pdb_beg
            else:
                offset = seqres_pos - seg.res_beg
            uniprot = seg.sp_beg + offset
            if seg.sp_beg <= uniprot <= seg.sp_end:
                return uniprot
            return None
    return None


def project_seqres_segments(
    seqres_segments: list,
    sifts_segments: list[SiftsSegment],
) -> tuple[str, list[int]] | None:
    """Return (uniprot accession, ordered UniProt positions) for a domain."""
    if not sifts_segments:
        return None
    uniprot = sifts_segments[0].uniprot
    if any(seg.uniprot != uniprot for seg in sifts_segments):
        return None

    positions: list[int] = []
    for segment in seqres_segments:
        for seqres_pos in range(segment.start, segment.end + 1):
            up = seqres_to_uniprot(seqres_pos, sifts_segments)
            if up is None:
                return None
            positions.append(up)
    if not positions:
        return None
    return uniprot, positions