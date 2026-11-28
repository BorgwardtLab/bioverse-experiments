import unittest

from cath_af_manifest.intervals import expand_ranges, merge_intervals, positions_to_ranges


class MergeIntervalsTests(unittest.TestCase):
    def test_merges_adjacent_segments(self):
        # 141 -> 142 has no gap, so these merge into one span, matching
        # how 1bek's two CATH domains (1-141,263-291) and (142-262) tile
        # the full chain back together.
        self.assertEqual(
            merge_intervals([(1, 141), (263, 291), (142, 262)]),
            [(1, 291)],
        )

    def test_keeps_real_gaps_separate(self):
        # 1kzl's two domains (1-89) and (102-202) leave residues 90-101
        # uncovered, so they must stay as two segments.
        self.assertEqual(merge_intervals([(1, 89), (102, 202)]), [(1, 89), (102, 202)])

    def test_merges_overlapping_segments(self):
        self.assertEqual(merge_intervals([(1, 10), (5, 15)]), [(1, 15)])

    def test_empty_input(self):
        self.assertEqual(merge_intervals([]), [])


class PositionsToRangesTests(unittest.TestCase):
    def test_collapses_contiguous_runs(self):
        self.assertEqual(
            positions_to_ranges([5, 6, 7, 10, 11, 20]), [(5, 7), (10, 11), (20, 20)]
        )

    def test_handles_unsorted_duplicates(self):
        self.assertEqual(positions_to_ranges([3, 1, 2, 2, 1]), [(1, 3)])

    def test_empty(self):
        self.assertEqual(positions_to_ranges([]), [])


class ExpandRangesTests(unittest.TestCase):
    def test_roundtrip(self):
        ranges = [(1, 3), (10, 12)]
        self.assertEqual(expand_ranges(ranges), [1, 2, 3, 10, 11, 12])
        self.assertEqual(positions_to_ranges(expand_ranges(ranges)), ranges)


if __name__ == "__main__":
    unittest.main()
