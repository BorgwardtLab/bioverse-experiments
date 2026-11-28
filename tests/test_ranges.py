from cath_af_manifest.ranges import clip_range, merge_ranges, total_length


def test_merge_ranges_adjacent_segments_combine():
    assert merge_ranges([(1, 141), (142, 262)]) == [(1, 262)]


def test_merge_ranges_overlapping_segments_combine():
    assert merge_ranges([(1, 50), (40, 100)]) == [(1, 100)]


def test_merge_ranges_keeps_true_gaps_separate():
    assert merge_ranges([(1, 89), (102, 202)]) == [(1, 89), (102, 202)]


def test_merge_ranges_handles_unsorted_input():
    assert merge_ranges([(50, 60), (1, 10)]) == [(1, 10), (50, 60)]


def test_merge_ranges_empty():
    assert merge_ranges([]) == []


def test_clip_range_full_overlap():
    assert clip_range((10, 20), (0, 100)) == (10, 20)


def test_clip_range_partial_overlap():
    assert clip_range((1, 100), (50, 150)) == (50, 100)


def test_clip_range_no_overlap():
    assert clip_range((1, 10), (20, 30)) is None


def test_total_length():
    assert total_length([(1, 10), (20, 25)]) == 16
