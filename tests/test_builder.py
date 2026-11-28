import unittest

from proteininvbench_af.builder import (
    ChainMapping,
    MappingSegment,
    crop_sequence,
    load_cath_ranges,
    merge_ranges,
)


class BuilderTests(unittest.TestCase):
    def test_merge_ranges_merges_touching_segments(self):
        self.assertEqual(merge_ranges([(5, 7), (1, 2), (3, 4), (10, 10)]), [(1, 7), (10, 10)])

    def test_chain_mapping_projects_partial_overlap(self):
        mapping = ChainMapping(
            accession="P05112",
            segments=(MappingSegment(2, 133, 22, 153),),
        )
        self.assertEqual(mapping.project_ranges([(1, 133)]), [(22, 153)])

    def test_crop_sequence_requires_complete_coverage(self):
        residues = {22: "A", 23: "C", 24: "D"}
        self.assertEqual(crop_sequence(residues, [(22, 24)]), "ACD")
        self.assertIsNone(crop_sequence(residues, [(22, 25)]))

    def test_load_cath_ranges_unions_all_domain_segments(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp_dir:
            from pathlib import Path

            cath_file = Path(tmp_dir) / "cath.txt"
            cath_file.write_text("1bekA01\t1-141,263-291\n1bekA02\t142-262\n")
            self.assertEqual(load_cath_ranges(cath_file)["1bek.A"], [(1, 291)])


if __name__ == "__main__":
    unittest.main()
