from __future__ import annotations


def uniprot_positions_to_ranges(positions: list[int]) -> list[list[int]]:
    """Collapse sorted UniProt positions into inclusive contiguous segments."""
    if not positions:
        return []
    sorted_pos = sorted(positions)
    ranges: list[list[int]] = []
    start = prev = sorted_pos[0]
    for pos in sorted_pos[1:]:
        if pos == prev + 1:
            prev = pos
            continue
        ranges.append([start, prev])
        start = prev = pos
    ranges.append([start, prev])
    return ranges