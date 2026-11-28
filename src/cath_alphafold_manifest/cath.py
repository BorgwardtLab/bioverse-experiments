"""CATH 4.2 domain boundaries in SEQRES numbering."""

from __future__ import annotations

from pathlib import Path


def parse_boundary_segments(text: str) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        start_s, end_s = part.split("-")
        segments.append((int(start_s), int(end_s)))
    return segments


def load_domain_boundaries(path: Path) -> dict[str, list[tuple[int, int]]]:
    """Load {domain_id: [(seqres_start, seqres_end), ...]}."""
    out: dict[str, list[tuple[int, int]]] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, segments = line.split("\t", 1)
            out[domain_id] = parse_boundary_segments(segments)
    return out


def chain_prefix_from_pib_name(name: str) -> str:
    """ProteinInvBench name '1a22.A' -> CATH prefix '1a22A'."""
    pdb_id, chain = name.split(".")
    return f"{pdb_id.lower()}{chain.upper()}"


def resolve_seqres_ranges(
    boundaries: dict[str, list[tuple[int, int]]],
    chain_name: str,
) -> list[tuple[int, int]] | None:
    """
    Collect SEQRES ranges for all CATH domains on this chain (sorted by domain id).

    Returns None when no CATH domain is defined for the chain.
    """
    prefix = chain_prefix_from_pib_name(chain_name)
    domain_ids = sorted(domain_id for domain_id in boundaries if domain_id.startswith(prefix))
    if not domain_ids:
        return None
    ranges: list[tuple[int, int]] = []
    for domain_id in domain_ids:
        ranges.extend(boundaries[domain_id])
    return ranges