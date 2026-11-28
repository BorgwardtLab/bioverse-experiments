"""End-to-end pipeline: ProteinInvBench chains -> AlphaFold-backed manifest."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .alphafold import AlphaFoldResolver
from .cath import CathDomainBoundaries
from .intervals import Interval, expand_ranges, positions_to_ranges
from .proteininvbench import Chain, load_chains
from .sifts import SiftsMapping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ManifestRow:
    domain_id: str
    split: str
    uniprot: str
    sequence: str
    ranges: List[Interval]

    def to_json_dict(self) -> dict:
        return {
            "domain_id": self.domain_id,
            "split": self.split,
            "uniprot": self.uniprot,
            "sequence": self.sequence,
            "ranges": [[lo, hi] for lo, hi in self.ranges],
        }


@dataclass(frozen=True)
class DroppedChain:
    domain_id: str
    reason: str
    detail: str = ""


@dataclass
class RawPaths:
    """Locations of the fixed raw/ inputs this pipeline reads."""

    raw_root: Path

    @property
    def chain_set(self) -> Path:
        return self.raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"

    @property
    def chain_set_splits(self) -> Path:
        return self.raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"

    @property
    def sifts_csv(self) -> Path:
        return self.raw_root / "SIFTS" / "pdb_chain_uniprot.csv"

    @property
    def cath_boundaries(self) -> Path:
        return self.raw_root / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"

    @property
    def alphafold_v4_swissprot_dir(self) -> Path:
        return self.raw_root / "AlphaFoldDB" / "v4" / "swissprot_pdb"

    @property
    def alphafold_api_cache_dir(self) -> Path:
        return self.raw_root / "AlphaFoldDB" / "api"


def _project_domain_to_uniprot(
    chain: Chain,
    seqres_segments: List[Interval],
    sifts_segments,
) -> Tuple[Optional[str], List[int]]:
    """Map a chain's CATH SEQRES segments onto UniProt residue numbers.

    Returns ``(chosen_accession, mapped_uniprot_positions)``. When the
    domain's residues are covered by more than one SIFTS accession
    (not expected for this dataset, but handled for robustness), the
    accession explaining the most mapped residues is kept and residues
    that mapped to a different accession are dropped.
    """
    positions_by_accession: Dict[str, List[int]] = defaultdict(list)
    for seqres_pos in expand_ranges(seqres_segments):
        for segment in sifts_segments:
            if segment.covers(seqres_pos):
                positions_by_accession[segment.sp_primary].append(
                    segment.to_uniprot(seqres_pos)
                )
                break

    if not positions_by_accession:
        return None, []

    chosen_accession = max(
        positions_by_accession,
        key=lambda acc: (len(positions_by_accession[acc]), acc),
    )
    return chosen_accession, positions_by_accession[chosen_accession]


def build_manifest(
    raw_root: Path, allow_network: bool = True
) -> Tuple[List[ManifestRow], List[DroppedChain]]:
    paths = RawPaths(Path(raw_root))

    chains = load_chains(paths.chain_set, paths.chain_set_splits)
    cath_boundaries = CathDomainBoundaries.load(paths.cath_boundaries)
    sifts_mapping = SiftsMapping.load(paths.sifts_csv)
    af_resolver = AlphaFoldResolver(
        v4_swissprot_dir=paths.alphafold_v4_swissprot_dir,
        api_cache_dir=paths.alphafold_api_cache_dir,
        allow_network=allow_network,
    )

    rows: List[ManifestRow] = []
    dropped: List[DroppedChain] = []

    for chain in sorted(chains, key=lambda c: c.domain_id):
        seqres_segments = cath_boundaries.resolve_chain_segments(
            chain.pdb_id, chain.chain_id
        )
        if seqres_segments is None:
            dropped.append(
                DroppedChain(chain.domain_id, "no_cath_domain", "no CATH domain found for chain")
            )
            continue

        sifts_segments = sifts_mapping.segments_for_chain(chain.pdb_id, chain.chain_id)
        if not sifts_segments:
            dropped.append(
                DroppedChain(
                    chain.domain_id, "no_uniprot_accession", "no SIFTS row for chain"
                )
            )
            continue

        accession, uniprot_positions = _project_domain_to_uniprot(
            chain, seqres_segments, sifts_segments
        )
        if accession is None or not uniprot_positions:
            dropped.append(
                DroppedChain(
                    chain.domain_id,
                    "no_uniprot_accession",
                    "CATH domain residues fall outside the SIFTS-covered range",
                )
            )
            continue

        ranges = positions_to_ranges(uniprot_positions)

        structure = af_resolver.resolve(accession)
        if structure is None:
            dropped.append(
                DroppedChain(
                    chain.domain_id,
                    "no_alphafold_structure",
                    f"no AlphaFold structure for {accession}",
                )
            )
            continue

        if not structure.covers(ranges):
            dropped.append(
                DroppedChain(
                    chain.domain_id,
                    "no_alphafold_structure",
                    f"AlphaFold structure for {accession} does not cover required "
                    f"residue ranges {ranges}",
                )
            )
            continue

        sequence = structure.crop(ranges)
        rows.append(
            ManifestRow(
                domain_id=chain.domain_id,
                split=chain.split,
                uniprot=accession,
                sequence=sequence,
                ranges=ranges,
            )
        )

    return rows, dropped


def write_manifest(rows: List[ManifestRow], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row.to_json_dict()))
            fh.write("\n")
