"""Parsing of the CATH 4.2 SEQRES-chopping domain boundary file.

Each line of ``cath-domain-boundaries-seqreschopping-v4_2_0.txt`` has the
form::

    1bekA01\t1-141,263-291

The domain identifier is ``<pdbid><chain><domain-number>`` (chain and
domain number are each padded to fixed widths), and the boundary is a
comma-separated list of inclusive residue ranges expressed in 1-based
SEQRES (author sequence) numbering -- the same numbering basis used by the
``RES_BEG``/``RES_END`` columns of the SIFTS PDB-to-UniProt mapping.

A single PDB chain can be covered by more than one CATH domain (multi-domain
chains); all domains whose identifier starts with the chain's PDB id and
chain letter are considered part of "the CATH domain structure" released
for that chain.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

SeqresRange = Tuple[int, int]


@dataclass(frozen=True)
class CathBoundaries:
    """Domain boundaries for every CATH domain, indexed for chain lookup."""

    ranges_by_domain: Dict[str, List[SeqresRange]]
    domains_by_chain: Dict[Tuple[str, str], List[str]]

    def domains_for_chain(self, pdb_id_lower: str, chain_id: str) -> List[str]:
        return self.domains_by_chain.get((pdb_id_lower, chain_id), [])

    def seqres_positions_for_chain(self, pdb_id_lower: str, chain_id: str) -> List[int]:
        """Union of every residue position covered by any domain of this chain."""

        positions: set[int] = set()
        for domain_id in self.domains_for_chain(pdb_id_lower, chain_id):
            for start, end in self.ranges_by_domain[domain_id]:
                positions.update(range(start, end + 1))
        return sorted(positions)


def _parse_seqres_chopping(spec: str) -> List[SeqresRange]:
    ranges = []
    for part in spec.split(","):
        start_str, end_str = part.split("-")
        ranges.append((int(start_str), int(end_str)))
    return ranges


def _domain_chain_key(domain_id: str) -> Tuple[str, str]:
    # Domain ids are "<4-char pdbid><1-char chain><2-char domain number>".
    pdb_id_lower = domain_id[:4].lower()
    chain_id = domain_id[4]
    return pdb_id_lower, chain_id


def load_cath_boundaries(path: Path) -> CathBoundaries:
    ranges_by_domain: Dict[str, List[SeqresRange]] = {}
    domains_by_chain: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, spec = line.split()
            ranges_by_domain[domain_id] = _parse_seqres_chopping(spec)
            domains_by_chain[_domain_chain_key(domain_id)].append(domain_id)

    for domains in domains_by_chain.values():
        domains.sort()

    return CathBoundaries(
        ranges_by_domain=ranges_by_domain,
        domains_by_chain=dict(domains_by_chain),
    )
