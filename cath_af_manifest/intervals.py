"""Helpers for working with sorted lists of inclusive integer intervals."""

from __future__ import annotations

from typing import Iterable, List, Tuple

Interval = Tuple[int, int]


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Merge overlapping or directly-adjacent inclusive integer intervals.

    ``(1, 141)`` and ``(142, 262)`` merge into ``(1, 262)`` because 141 and
    142 are consecutive integers, i.e. there is no gap between them.
    """
    ordered = sorted((lo, hi) for lo, hi in intervals if lo <= hi)
    merged: List[Interval] = []
    for lo, hi in ordered:
        if merged and lo <= merged[-1][1] + 1:
            prev_lo, prev_hi = merged[-1]
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def positions_to_ranges(positions: Iterable[int]) -> List[Interval]:
    """Collapse a set/iterable of integers into sorted contiguous ranges."""
    ordered = sorted(set(positions))
    if not ordered:
        return []
    ranges: List[Interval] = []
    start = prev = ordered[0]
    for value in ordered[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append((start, prev))
        start = prev = value
    ranges.append((start, prev))
    return ranges


def expand_ranges(ranges: Iterable[Interval]) -> List[int]:
    """Expand a list of inclusive ranges back into individual positions."""
    positions: List[int] = []
    for lo, hi in ranges:
        positions.extend(range(lo, hi + 1))
    return positions
