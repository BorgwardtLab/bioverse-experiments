"""Map SEQRES residue positions to UniProt via SIFTS pdb_chain_uniprot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SiftsMapping:
    uniprot: str
    res_beg: int
    res_end: int
    sp_beg: int
    sp_end: int

    def seqres_to_uniprot(self, seqres: int) -> int:
        """Map a CATH SEQRES index onto UniProt coordinates for this PDB chain."""
        return self.sp_beg + (seqres - self.res_beg)


def load_sifts(path: Path) -> dict[str, SiftsMapping]:
    """Load {pdb.chain_key: mapping} where key is like '1a22.A'."""
    out: dict[str, SiftsMapping] = {}
    with path.open() as handle:
        for line in handle:
            if line.startswith("#") or line.startswith("PDB"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            pdb, chain, uniprot = parts[0], parts[1], parts[2]
            res_beg, res_end = int(parts[3]), int(parts[4])
            sp_beg, sp_end = int(parts[7]), int(parts[8])
            key = f"{pdb.lower()}.{chain.upper()}"
            out[key] = SiftsMapping(uniprot, res_beg, res_end, sp_beg, sp_end)
    return out


def clip_seqres_to_sifts(
    mapping: SiftsMapping,
    seqres_ranges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Keep only SEQRES segments that overlap the SIFTS-mapped polymer span."""
    clipped: list[tuple[int, int]] = []
    for start, end in seqres_ranges:
        clip_start = max(start, mapping.res_beg)
        clip_end = min(end, mapping.res_end)
        if clip_start <= clip_end:
            clipped.append((clip_start, clip_end))
    return clipped


def project_seqres_ranges(
    mapping: SiftsMapping,
    seqres_ranges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Project inclusive SEQRES ranges to inclusive UniProt ranges."""
    mapped_segments = clip_seqres_to_sifts(mapping, seqres_ranges)
    uniprot_ranges: list[tuple[int, int]] = []
    for start, end in mapped_segments:
        u_start = mapping.seqres_to_uniprot(start)
        u_end = mapping.seqres_to_uniprot(end)
        if u_start > u_end:
            u_start, u_end = u_end, u_start
        uniprot_ranges.append((u_start, u_end))
    return uniprot_ranges