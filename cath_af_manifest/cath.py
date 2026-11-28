"""Resolve CATH 4.2 domain boundaries (SEQRES numbering) for a PDB chain.

The boundary file ships one line per CATH *domain*:

    1bekA01\t1-141,263-291
    1bekA02\t142-262

The domain id is ``<pdbid><chain><NN>`` where ``NN`` is a zero-padded
domain serial number within the chain. A chain can have more than one
CATH domain (as above); ProteinInvBench's "CATH 4.2" chain set keeps the
whole PDB chain, so the structure that was released for that chain is
the union of every CATH domain defined on it.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .intervals import Interval, merge_intervals

_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")


@dataclass(frozen=True)
class CathDomain:
    domain_id: str
    segments: List[Interval]


class CathDomainBoundaries:
    """Index of CATH domain boundaries, keyed by the 4-character PDB id."""

    def __init__(self, domains_by_pdb_id: Dict[str, List[CathDomain]]):
        self._domains_by_pdb_id = domains_by_pdb_id

    @classmethod
    def load(cls, boundaries_path: Path) -> "CathDomainBoundaries":
        domains_by_pdb_id: Dict[str, List[CathDomain]] = defaultdict(list)
        with open(boundaries_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                domain_id, _, ranges_field = line.partition("\t")
                if not ranges_field:
                    # Fall back to whitespace splitting just in case.
                    domain_id, ranges_field = line.split(None, 1)
                segments = _parse_ranges(ranges_field)
                pdb_id = domain_id[:4]
                domains_by_pdb_id[pdb_id].append(
                    CathDomain(domain_id=domain_id, segments=segments)
                )
        return cls(dict(domains_by_pdb_id))

    def domains_for_chain(self, pdb_id: str, chain_id: str) -> List[CathDomain]:
        """Every CATH domain whose id is ``pdb_id + chain_id + <2 digits>``."""
        candidates = self._domains_by_pdb_id.get(pdb_id, [])
        prefix = pdb_id + chain_id
        matches = []
        for domain in candidates:
            suffix = domain.domain_id[len(prefix):]
            if domain.domain_id.startswith(prefix) and len(suffix) == 2 and suffix.isdigit():
                matches.append(domain)
        return matches

    def resolve_chain_segments(
        self, pdb_id: str, chain_id: str
    ) -> Optional[List[Interval]]:
        """Union of SEQRES segments across every domain on this chain.

        Returns ``None`` when the chain has no CATH domain at all (i.e.
        no domain could be resolved for it).
        """
        domains = self.domains_for_chain(pdb_id, chain_id)
        if not domains:
            return None
        all_segments: List[Interval] = []
        for domain in domains:
            all_segments.extend(domain.segments)
        return merge_intervals(all_segments)


def _parse_ranges(field: str) -> List[Interval]:
    segments: List[Interval] = []
    for chunk in field.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        match = _RANGE_RE.match(chunk)
        if not match:
            raise ValueError(f"Could not parse CATH range chunk {chunk!r}")
        start, end = int(match.group(1)), int(match.group(2))
        segments.append((start, end))
    return segments
