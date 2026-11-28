"""Parse the SIFTS best-isoform PDB-chain-to-UniProt mapping CSV.

``pdb_chain_uniprot.csv`` maps, per PDB chain, a span of 1-indexed SEQRES
residue positions (``RES_BEG``..``RES_END``) linearly onto a span of UniProt
residue numbers (``SP_BEG``..``SP_END``) of a given accession
(``SP_PRIMARY``). A chain can have more than one such row (e.g. when SIFTS
had to describe the mapping as several distinct linear segments); each row
is only trustworthy as a *linear* (constant-offset) projection when its
SEQRES span and its UniProt span have the same length -- otherwise the row
hides an internal insertion/deletion that a simple offset cannot resolve.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from cath_af_manifest.ranges import Range, clip_range


@dataclass(frozen=True)
class SiftsSegment:
    pdb_id: str
    chain_id: str
    uniprot_accession: str
    res_range: Range  # SEQRES numbering, inclusive
    sp_range: Range  # UniProt numbering, inclusive

    @property
    def is_linear(self) -> bool:
        """Whether this row's SEQRES and UniProt spans have equal length.

        Only a linear row can be projected with a single constant offset;
        a length mismatch means SIFTS collapsed an internal indel into this
        one summary row and the true residue-by-residue correspondence is
        not recoverable from this file alone.
        """
        res_start, res_end = self.res_range
        sp_start, sp_end = self.sp_range
        return (res_end - res_start) == (sp_end - sp_start)

    @property
    def offset(self) -> int:
        return self.sp_range[0] - self.res_range[0]

    def project(self, seqres_range: Range) -> Range | None:
        """Project a SEQRES sub-range onto UniProt numbers.

        Returns ``None`` when this row is not linear, or when
        ``seqres_range`` does not overlap this row's SEQRES span at all.
        The returned range covers only the overlapping portion (the caller
        is responsible for handling any part of ``seqres_range`` that falls
        outside this row's span).
        """
        if not self.is_linear:
            return None
        clipped = clip_range(seqres_range, self.res_range)
        if clipped is None:
            return None
        start, end = clipped
        offset = self.offset
        return (start + offset, end + offset)


def load_sifts_segments(csv_path: Path) -> list[SiftsSegment]:
    """Parse ``pdb_chain_uniprot.csv`` (one leading `#`-comment line, then a header)."""
    segments: list[SiftsSegment] = []
    with csv_path.open(newline="") as fh:
        lines = fh.readlines()

    body_lines = [line for line in lines if not line.startswith("#")]
    reader = csv.DictReader(body_lines)
    for row in reader:
        res_beg = int(row["RES_BEG"])
        res_end = int(row["RES_END"])
        sp_beg = int(row["SP_BEG"])
        sp_end = int(row["SP_END"])
        segments.append(
            SiftsSegment(
                pdb_id=row["PDB"],
                chain_id=row["CHAIN"],
                uniprot_accession=row["SP_PRIMARY"],
                res_range=(res_beg, res_end),
                sp_range=(sp_beg, sp_end),
            )
        )
    return segments


def group_segments_by_chain(
    segments: list[SiftsSegment],
) -> dict[tuple[str, str], list[SiftsSegment]]:
    grouped: dict[tuple[str, str], list[SiftsSegment]] = defaultdict(list)
    for segment in segments:
        grouped[(segment.pdb_id, segment.chain_id)].append(segment)
    return dict(grouped)
