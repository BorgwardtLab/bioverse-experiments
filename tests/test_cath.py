import tempfile
import unittest
from pathlib import Path

from cath_af_manifest.cath import CathDomainBoundaries

_FIXTURE = """\
1bekA01\t1-141,263-291
1bekA02\t142-262
1kzlA01\t1-89
1kzlA02\t102-202
4wjg400\t1-261
"""


class CathDomainBoundariesTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        path = Path(self._tmpdir.name) / "boundaries.txt"
        path.write_text(_FIXTURE)
        self.boundaries = CathDomainBoundaries.load(path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_multi_domain_chain_merges_to_full_span(self):
        self.assertEqual(self.boundaries.resolve_chain_segments("1bek", "A"), [(1, 291)])

    def test_multi_domain_chain_with_real_gap(self):
        self.assertEqual(
            self.boundaries.resolve_chain_segments("1kzl", "A"), [(1, 89), (102, 202)]
        )

    def test_digit_chain_id(self):
        self.assertEqual(self.boundaries.resolve_chain_segments("4wjg", "4"), [(1, 261)])

    def test_unknown_chain_returns_none(self):
        self.assertIsNone(self.boundaries.resolve_chain_segments("xxxx", "A"))

    def test_does_not_confuse_other_chains_of_same_pdb(self):
        self.assertIsNone(self.boundaries.resolve_chain_segments("1bek", "B"))


if __name__ == "__main__":
    unittest.main()
