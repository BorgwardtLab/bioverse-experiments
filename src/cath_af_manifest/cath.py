"""Parse CATH 4.2 SEQRES domain boundaries and group them by PDB chain.

A CATH domain identifier is ``<pdb-id (4 chars)><chain-id (1 char)><domain
number (2 digits)>``, e.g. ``1a22A00`` or ``1bekA02``. A single PDB chain can
host more than one CATH domain (multi-domain chains); the boundaries of each
domain are given as 1-indexed, inclusive SEQRES residue ranges, possibly with
several comma-separated discontinuous segments, e.g. ``1-141,263-291``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from cath_af_manifest.ranges import Range


@dataclass(frozen=True)
class CathDomain:
    domain_id: str
    pdb_id: str
    chain_id: str
    domain_number: str
    segments: list[Range]


def _parse_domain_id(domain_id: str) -> tuple[str, str, str]:
    if len(domain_id) < 7:
        raise ValueError(f"Unexpected CATH domain id: {domain_id!r}")
    pdb_id = domain_id[0:4]
    chain_id = domain_id[4]
    domain_number = domain_id[5:7]
    return pdb_id, chain_id, domain_number


def _parse_segments(spec: str) -> list[Range]:
    segments: list[Range] = []
    for part in spec.split(","):
        start_str, end_str = part.split("-")
        segments.append((int(start_str), int(end_str)))
    return segments


def load_cath_domains(boundaries_path: Path) -> list[CathDomain]:
    """Parse ``cath-domain-boundaries-seqreschopping-*.txt``."""
    domains: list[CathDomain] = []
    with boundaries_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            domain_id, spec = line.split()
            pdb_id, chain_id, domain_number = _parse_domain_id(domain_id)
            segments = _parse_segments(spec)
            domains.append(
                CathDomain(
                    domain_id=domain_id,
                    pdb_id=pdb_id,
                    chain_id=chain_id,
                    domain_number=domain_number,
                    segments=segments,
                )
            )
    return domains


def group_domains_by_chain(
    domains: list[CathDomain],
) -> dict[tuple[str, str], list[CathDomain]]:
    """Group domains by ``(pdb_id, chain_id)``."""
    grouped: dict[tuple[str, str], list[CathDomain]] = defaultdict(list)
    for domain in domains:
        grouped[(domain.pdb_id, domain.chain_id)].append(domain)
    return dict(grouped)
