"""End-to-end pipeline: ProteinInvBench chains -> AlphaFold-cropped manifest.

For every ProteinInvBench CATH 4.2 chain:

1. Resolve the CATH 4.2 domain(s) covering that PDB chain, in SEQRES
   (author sequence) numbering.
2. Project those SEQRES positions onto UniProt numbers via SIFTS.
3. Resolve the UniProt accession's AlphaFold Swiss-Prot v4 structure
   (local file, local API cache, or the live AlphaFold API).
4. Crop that structure's sequence to the projected UniProt ranges.

A chain is dropped -- not emitted, never faked -- the moment any of those
steps fails to resolve: no CATH domain, no UniProt accession/overlap, or no
AlphaFold structure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from .alphafold_source import AlphaFoldResolutionError, AlphaFoldSource
from .cath_boundaries import CathBoundaries, load_cath_boundaries
from .chain_set import ChainEntry, iter_chain_entries
from .sifts import SiftsMapping, load_sifts_mapping

logger = logging.getLogger(__name__)

InclusiveRange = Tuple[int, int]


@dataclass(frozen=True)
class ManifestRow:
    domain_id: str
    split: str
    uniprot: str
    sequence: str
    ranges: List[InclusiveRange]

    def to_json_dict(self) -> dict:
        return {
            "domain_id": self.domain_id,
            "split": self.split,
            "uniprot": self.uniprot,
            "sequence": self.sequence,
            "ranges": [list(r) for r in self.ranges],
        }


@dataclass
class BuildStats:
    total_chains: int = 0
    kept: int = 0
    dropped_no_domain: int = 0
    dropped_no_uniprot: int = 0
    dropped_no_structure: int = 0
    structures_from_network: int = 0

    def as_dict(self) -> dict:
        return {
            "total_chains": self.total_chains,
            "kept": self.kept,
            "dropped_no_domain": self.dropped_no_domain,
            "dropped_no_uniprot": self.dropped_no_uniprot,
            "dropped_no_structure": self.dropped_no_structure,
            "dropped_total": self.total_chains - self.kept,
            "structures_from_network": self.structures_from_network,
        }


def _to_contiguous_ranges(positions: List[int]) -> List[InclusiveRange]:
    if not positions:
        return []
    ranges: List[InclusiveRange] = []
    start = prev = positions[0]
    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        ranges.append((start, prev))
        start = prev = pos
    ranges.append((start, prev))
    return ranges


def _resolve_uniprot_ranges(
    entry: ChainEntry,
    boundaries: CathBoundaries,
    sifts_by_chain: Dict[Tuple[str, str], SiftsMapping],
) -> Optional[Tuple[str, List[InclusiveRange]]]:
    """Resolve (accession, UniProt ranges) covering this chain's CATH domain(s)."""

    seqres_positions = boundaries.seqres_positions_for_chain(entry.pdb_id_lower, entry.chain_id)
    if not seqres_positions:
        logger.debug("%s: no CATH domain found", entry.domain_id)
        return None

    sifts_mapping = sifts_by_chain.get((entry.pdb_id_lower, entry.chain_id))
    if sifts_mapping is None:
        logger.debug("%s: no SIFTS mapping found", entry.domain_id)
        return None

    accession = sifts_mapping.primary_accession()
    if accession is None:
        logger.debug("%s: no UniProt accession in SIFTS mapping", entry.domain_id)
        return None

    mapped = (sifts_mapping.to_uniprot(pos, accession) for pos in seqres_positions)
    uniprot_positions = sorted({pos for pos in mapped if pos is not None})
    if not uniprot_positions:
        logger.debug("%s: CATH domain does not overlap the SIFTS-mapped range", entry.domain_id)
        return None

    return accession, _to_contiguous_ranges(uniprot_positions)


def _crop_sequence(full_sequence: str, ranges: List[InclusiveRange]) -> Tuple[str, List[InclusiveRange]]:
    """Crop ``full_sequence`` (1-indexed) to ``ranges``, clipping to its length."""

    clipped_ranges: List[InclusiveRange] = []
    pieces: List[str] = []
    seq_len = len(full_sequence)
    for start, end in ranges:
        clipped_start = max(start, 1)
        clipped_end = min(end, seq_len)
        if clipped_start > clipped_end:
            continue
        clipped_ranges.append((clipped_start, clipped_end))
        pieces.append(full_sequence[clipped_start - 1 : clipped_end])
    return "".join(pieces), clipped_ranges


def build_manifest_rows(
    chain_set_path: Path,
    splits_path: Path,
    sifts_path: Path,
    cath_boundaries_path: Path,
    alphafold_source: AlphaFoldSource,
) -> Iterator[Tuple[Optional[ManifestRow], str]]:
    """Yield ``(row_or_None, drop_reason_or_"")`` for every chain in order.

    ``row_or_None`` is ``None`` exactly when the chain was dropped, in which
    case the second element names why (``"no_domain"``, ``"no_uniprot"``, or
    ``"no_structure"``).
    """

    boundaries = load_cath_boundaries(cath_boundaries_path)
    sifts_by_chain = load_sifts_mapping(sifts_path)

    for entry in iter_chain_entries(chain_set_path, splits_path):
        resolved = _resolve_uniprot_ranges(entry, boundaries, sifts_by_chain)
        if resolved is None:
            seqres_positions = boundaries.seqres_positions_for_chain(
                entry.pdb_id_lower, entry.chain_id
            )
            reason = "no_domain" if not seqres_positions else "no_uniprot"
            yield None, reason
            continue

        accession, ranges = resolved

        try:
            full_sequence = alphafold_source.get_sequence(accession)
        except AlphaFoldResolutionError as exc:
            logger.info("%s: %s", entry.domain_id, exc)
            yield None, "no_structure"
            continue

        cropped_sequence, clipped_ranges = _crop_sequence(full_sequence, ranges)
        if not cropped_sequence:
            logger.info(
                "%s: UniProt ranges do not overlap the resolved AlphaFold structure",
                entry.domain_id,
            )
            yield None, "no_structure"
            continue

        yield (
            ManifestRow(
                domain_id=entry.domain_id,
                split=entry.split,
                uniprot=accession,
                sequence=cropped_sequence,
                ranges=clipped_ranges,
            ),
            "",
        )


def build_manifest(
    chain_set_path: Path,
    splits_path: Path,
    sifts_path: Path,
    cath_boundaries_path: Path,
    alphafold_source: AlphaFoldSource,
) -> Tuple[List[ManifestRow], BuildStats]:
    rows: List[ManifestRow] = []
    stats = BuildStats()

    for row, reason in build_manifest_rows(
        chain_set_path, splits_path, sifts_path, cath_boundaries_path, alphafold_source
    ):
        stats.total_chains += 1
        if row is None:
            if reason == "no_domain":
                stats.dropped_no_domain += 1
            elif reason == "no_uniprot":
                stats.dropped_no_uniprot += 1
            else:
                stats.dropped_no_structure += 1
            continue
        rows.append(row)
        stats.kept += 1

    stats.structures_from_network = sum(
        1 for resolution in alphafold_source.resolutions.values() if resolution == "api"
    )
    return rows, stats
