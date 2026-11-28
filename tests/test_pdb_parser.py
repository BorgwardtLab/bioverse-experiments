import unittest

from cath_af_manifest.pdb_parser import parse_ca_residues, three_to_one

_SAMPLE_PDB = (
    "ATOM      1  N   GLN A   1       9.966  15.938  -9.552  1.00 78.50           N  \n"
    "ATOM      2  CA  GLN A   1      10.217  15.771  -8.101  1.00 78.50           C  \n"
    "ATOM      3  C   GLN A   1      11.342  14.792  -7.745  1.00 78.50           C  \n"
    "ATOM      9  CA  PHE A   2      10.000  10.000   0.000  1.00 78.50           C  \n"
    "ATOM     10  CA  ALA B   1       0.000   0.000   0.000  1.00 78.50           C  \n"
    "TER\n"
    "END\n"
)


class PdbParserTests(unittest.TestCase):
    def test_three_to_one(self):
        self.assertEqual(three_to_one("GLN"), "Q")
        self.assertEqual(three_to_one("ala"), "A")
        self.assertEqual(three_to_one("XYZ"), "X")

    def test_parses_single_ca_per_residue_for_requested_chain(self):
        residues = parse_ca_residues(_SAMPLE_PDB, chain_id="A")
        self.assertEqual(residues, {1: "Q", 2: "F"})

    def test_filters_by_chain(self):
        residues = parse_ca_residues(_SAMPLE_PDB, chain_id="B")
        self.assertEqual(residues, {1: "A"})


if __name__ == "__main__":
    unittest.main()
