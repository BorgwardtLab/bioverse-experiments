import tempfile
import unittest
from pathlib import Path

from cath_af_manifest.sifts import SiftsMapping

_FIXTURE = """\
# 2026/08/03 - 16:01 | PDB: 31.26 | UniProt: 2026.03
PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END
1bek,A,P00431,1,291,4,294,71,361
1cgn,A,P00138,1,127,1,,1,127
1vrs,D,P36655,1,128,,,438,565
"""


class SiftsMappingTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        path = Path(self._tmpdir.name) / "sifts.csv"
        path.write_text(_FIXTURE)
        self.sifts = SiftsMapping.load(path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_offset_mapping(self):
        [segment] = self.sifts.segments_for_chain("1bek", "A")
        self.assertEqual(segment.sp_primary, "P00431")
        self.assertTrue(segment.covers(1))
        self.assertTrue(segment.covers(291))
        self.assertFalse(segment.covers(292))
        self.assertEqual(segment.to_uniprot(1), 71)
        self.assertEqual(segment.to_uniprot(291), 361)

    def test_identity_offset(self):
        [segment] = self.sifts.segments_for_chain("1cgn", "A")
        self.assertEqual(segment.to_uniprot(1), 1)
        self.assertEqual(segment.to_uniprot(127), 127)

    def test_unknown_chain(self):
        self.assertEqual(self.sifts.segments_for_chain("xxxx", "A"), [])


if __name__ == "__main__":
    unittest.main()
