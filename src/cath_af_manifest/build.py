"""Orchestrate the ProteinInvBench-CATH4.2-on-AlphaFold manifest build.

For every ProteinInvBench CATH 4.2 chain:

1. Resolve its CATH 4.2 domain(s) (:mod:`cath_af_manifest.cath`) and merge
   their SEQRES boundaries into the chain's domain-covered SEQRES ranges.
2. Project those SEQRES ranges onto UniProt residue numbers through SIFTS
   (:mod:`cath_af_manifest.sifts`), accepting only linear (constant-offset)
   SIFTS rows.
3. Resolve the UniProt accession's AlphaFold Swiss-Prot v4 structure
   (:mod:`cath_af_manifest.alphafold`), locally first, then via the API.
4. Crop the structure to the projected UniProt ranges and read off its
   sequence (:mod:`cath_af_manifest.pdb_io`).

A chain is dropped -- no row is emitted -- whenever any step cannot be
resolved. See :data:`DropReason` for the possible reasons.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from cath_af_manifest.alphafold import resolve_structure
from cath_af_manifest.cath import group_domains_by_chain, load_cath_domains
from cath_af_manifest.pdb_io import read_residues_by_number
from cath_af_manifest.ranges import Range, merge_ranges
from cath_af_manifest.sifts import SiftsSegment, group_segments_by_chain, load_sifts_segments
from cath_af_manifest.splits import ChainEntry, load_chain_entries

logger = logging.getLogger(__name__)

#: Human-readable reasons a chain was dropped, keyed by chain name.
DropReason = str


@dataclass
class ManifestRow:
    domain_id: str
    split: str
    uniprot: str
    sequence: str
    ranges: list[Range]

    def to_json_dict(self) -> dict:
        return {
            "domain_id": self.domain_id,
            "split": self.split,
            "uniprot": self.uniprot,
            "sequence": self.sequence,
            "ranges": [list(r) for r in self.ranges],
        }


@dataclass
class BuildResult:
    rows: list[ManifestRow] = field(default_factory=list)
    dropped: dict[str, DropReason] = field(default_factory=dict)

    @property
    def total_chains(self) -> int:
        return len(self.rows) + len(self.dropped)


class _AmbiguousAccession(Exception):
    def __init__(self, accessions: set[str]):
        self.accessions = accessions


def _project_to_uniprot(
    seqres_segments: list[Range], sifts_rows: list[SiftsSegment]
) -> tuple[str, list[Range]] | None:
    """Project merged CATH SEQRES segments onto UniProt ranges via SIFTS.

    Returns ``(accession, uniprot_ranges)`` or ``None`` when no segment
    overlaps any linear SIFTS row for this chain. Raises
    :class:`_AmbiguousAccession` if different, non-overlap-resolving rows
    would require projecting onto more than one UniProt accession.
    """
    pieces: list[tuple[int, Range, str]] = []
    for segment in seqres_segments:
        for row in sifts_rows:
            mapped = row.project(segment)
            if mapped is not None:
                pieces.append((segment[0], mapped, row.uniprot_accession))

    if not pieces:
        return None

    accessions = {accession for _, _, accession in pieces}
    if len(accessions) > 1:
        raise _AmbiguousAccession(accessions)

    accession = next(iter(accessions))
    pieces.sort(key=lambda piece: piece[0])
    uniprot_ranges = merge_ranges([mapped for _, mapped, _ in pieces])
    return accession, uniprot_ranges


def _crop_sequence(
    residues_by_number: dict[int, str], uniprot_ranges: list[Range]
) -> str | None:
    """Read off the one-letter sequence covering ``uniprot_ranges`` in order.

    Returns ``None`` if the structure is missing a residue anywhere in the
    requested ranges.
    """
    chars: list[str] = []
    for start, end in uniprot_ranges:
        for position in range(start, end + 1):
            residue = residues_by_number.get(position)
            if residue is None:
                return None
            chars.append(residue)
    return "".join(chars)


def _resolve_chain(
    entry: ChainEntry,
    domains_by_chain,
    sifts_by_chain,
    alphafold_root: Path,
    fetch_cache_dir: Path,
    allow_fetch: bool,
) -> tuple[ManifestRow | None, DropReason | None]:
    key = (entry.pdb_id, entry.chain_id)

    domains = domains_by_chain.get(key)
    if not domains:
        return None, "no_cath_domain"

    seqres_segments = merge_ranges(
        [segment for domain in domains for segment in domain.segments]
    )

    sifts_rows = sifts_by_chain.get(key)
    if not sifts_rows:
        return None, "no_uniprot_accession"

    try:
        projection = _project_to_uniprot(seqres_segments, sifts_rows)
    except _AmbiguousAccession as exc:
        return None, f"ambiguous_uniprot_accession:{sorted(exc.accessions)}"

    if projection is None:
        return None, "no_uniprot_accession"
    accession, uniprot_ranges = projection

    resolved_structure = resolve_structure(
        accession, alphafold_root, fetch_cache_dir, allow_fetch=allow_fetch
    )
    if resolved_structure is None:
        return None, f"no_alphafold_structure:{accession}"

    residues_by_number = read_residues_by_number(resolved_structure.path)
    sequence = _crop_sequence(residues_by_number, uniprot_ranges)
    if sequence is None:
        return None, f"alphafold_structure_missing_residues:{accession}"

    row = ManifestRow(
        domain_id=entry.name,
        split=entry.split,
        uniprot=accession,
        sequence=sequence,
        ranges=uniprot_ranges,
    )
    return row, None


def build_manifest(
    raw_dir: Path,
    fetch_cache_dir: Path,
    allow_fetch: bool = True,
) -> BuildResult:
    """Build the full manifest from the ``raw/`` input directory.

    Parameters
    ----------
    raw_dir:
        Path to the task's ``raw`` directory (containing ``ProteinInvBench``,
        ``SIFTS``, ``CATH`` and ``AlphaFoldDB`` subdirectories).
    fetch_cache_dir:
        Directory to cache any AlphaFold structures fetched live from the
        API in (kept separate from ``raw_dir`` so the input stays untouched).
    allow_fetch:
        When ``False``, never attempt a live AlphaFold API fetch; a missing
        local structure is simply treated as unresolvable.
    """
    proteininvbench_dir = raw_dir / "ProteinInvBench" / "data" / "cath4.2"
    sifts_csv = raw_dir / "SIFTS" / "pdb_chain_uniprot.csv"
    cath_boundaries = (
        raw_dir / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    alphafold_root = raw_dir / "AlphaFoldDB"

    entries = load_chain_entries(proteininvbench_dir)
    domains_by_chain = group_domains_by_chain(load_cath_domains(cath_boundaries))
    sifts_by_chain = group_segments_by_chain(load_sifts_segments(sifts_csv))

    result = BuildResult()
    for entry in entries:
        row, drop_reason = _resolve_chain(
            entry,
            domains_by_chain,
            sifts_by_chain,
            alphafold_root,
            fetch_cache_dir,
            allow_fetch,
        )
        if row is not None:
            result.rows.append(row)
        else:
            assert drop_reason is not None
            result.dropped[entry.name] = drop_reason
            logger.info("Dropping %s: %s", entry.name, drop_reason)

    return result
