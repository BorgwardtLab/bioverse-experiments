"""Small helpers for working with 1-indexed, inclusive integer ranges."""

from __future__ import annotations

Range = tuple[int, int]


def merge_ranges(segments: list[Range]) -> list[Range]:
    """Merge overlapping or directly-adjacent inclusive ranges.

    Input ranges need not be sorted or disjoint. ``(1, 10)`` and ``(11, 20)``
    are adjacent (no gap) and are merged into ``(1, 20)``.
    """
    if not segments:
        return []
    ordered = sorted(segments)
    merged: list[list[int]] = [list(ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1] + 1:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def clip_range(segment: Range, bounds: Range) -> Range | None:
    """Clip ``segment`` to the overlap with ``bounds``.

    Returns ``None`` when the two ranges do not overlap at all.
    """
    start = max(segment[0], bounds[0])
    end = min(segment[1], bounds[1])
    if start > end:
        return None
    return (start, end)


def total_length(segments: list[Range]) -> int:
    return sum(e - s + 1 for s, e in segments)
