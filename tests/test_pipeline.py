import unittest
from collections import Counter
from pathlib import Path

from cath_af_manifest.pipeline import build_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = REPO_ROOT / "raw"


@unittest.skipUnless(RAW_ROOT.is_dir(), "raw/ fixture data is not present")
class BuildManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # allow_network=False: everything this fixed 80-chain subsample
        # needs is already shipped under raw/AlphaFoldDB/, so the
        # pipeline must not need the network to reach its final answer.
        cls.rows, cls.dropped = build_manifest(RAW_ROOT, allow_network=False)
        cls.rows_by_id = {row.domain_id: row for row in cls.rows}

    def test_row_and_drop_counts(self):
        self.assertEqual(len(self.rows), 68)
        self.assertEqual(len(self.dropped), 12)

    def test_split_names_are_normalized(self):
        splits = Counter(row.split for row in self.rows)
        self.assertEqual(set(splits), {"train", "val", "test"})
        self.assertEqual(sum(splits.values()), 68)

    def test_drop_reasons(self):
        reasons = Counter(d.reason for d in self.dropped)
        self.assertEqual(reasons["no_uniprot_accession"], 4)
        self.assertEqual(reasons["no_alphafold_structure"], 8)

    def test_multi_domain_chain_merges_into_single_range(self):
        row = self.rows_by_id["1bek.A"]
        self.assertEqual(row.uniprot, "P00431")
        self.assertEqual(row.ranges, [(71, 361)])
        self.assertEqual(len(row.sequence), 291)

    def test_chain_with_a_genuine_gap_keeps_two_ranges(self):
        row = self.rows_by_id["1kzl.A"]
        self.assertEqual(row.ranges, [(1, 89), (102, 202)])
        self.assertEqual(len(row.sequence), 89 - 1 + 1 + (202 - 102 + 1))

    def test_digit_chain_id_is_handled(self):
        row = self.rows_by_id["4wjg.4"]
        self.assertEqual(row.uniprot, "I7BA80")
        self.assertEqual(row.ranges, [(36, 296)])

    def test_every_row_sequence_length_matches_its_ranges(self):
        for row in self.rows:
            expected_len = sum(hi - lo + 1 for lo, hi in row.ranges)
            self.assertEqual(
                len(row.sequence), expected_len, msg=f"{row.domain_id} length mismatch"
            )

    def test_dropped_chains_do_not_appear_in_rows(self):
        dropped_ids = {d.domain_id for d in self.dropped}
        row_ids = {row.domain_id for row in self.rows}
        self.assertEqual(dropped_ids & row_ids, set())


if __name__ == "__main__":
    unittest.main()
