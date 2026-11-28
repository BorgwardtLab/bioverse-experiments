"""CATH 4.2 domain boundaries on PDB SEQRES numbering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CathDomain:
    domain_id: str
    segments: tuple[tuple[int, int], ...]


def _parse_segments(spec: str) -> tuple[tuple[int, int], ...]:
    parts: list[tuple[int, int]] = []
    for piece in spec.split(","):
        start_s, end_s = piece.split("-")
        parts.append((int(start_s), int(end_s)))
    return tuple(parts)


def load_cath_domains(path: Path) -> dict[str, list[CathDomain]]:
    """Group CATH domains by ProteinInvBench chain name (pdb.chain)."""
    by_chain: dict[str, list[CathDomain]] = {}
    pattern = re.compile(r"^([0-9a-z]{4})([A-Za-z0-9])(\d{2})$")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        domain_id, spec = line.split("\t", 1)
        match = pattern.match(domain_id)
        if not match:
            continue
        pdb, chain, _num = match.groups()
        chain_name = f"{pdb}.{chain}"
        by_chain.setdefault(chain_name, []).append(
            CathDomain(domain_id=domain_id, segments=_parse_segments(spec.strip()))
        )
    for chain_name in by_chain:
        by_chain[chain_name].sort(key=lambda d: d.domain_id)
    return by_chain


def cath_segments_for_chain(
    domains: list[CathDomain] | None,
) -> list[tuple[int, int]]:
    """All SEQRES segments for the chain's CATH domain assignment."""
    if not domains:
        return []
    segments: list[tuple[int, int]] = []
    for domain in domains:
        segments.extend(domain.segments)
    return segments