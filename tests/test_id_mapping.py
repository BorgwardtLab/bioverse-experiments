"""Unit tests for mapping helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cath_afbench.id_mapping import (
    SiftsSegment,
    crop_sequence,
    domain_length,
    map_seqres_range,
    merge_ranges,
    parse_cath_boundary_line,
    parse_invbench_name,
    pick_cath_domain,
    residue_sequences,
)


class IdMappingTests(unittest.TestCase):
    def test_parse_invbench_name(self) -> None:
        self.assertEqual(parse_invbench_name("12as.A"), ("12AS", "A"))

    def test_parse_cath_boundary_line(self) -> None:
        self.assertEqual(
            parse_cath_boundary_line("10gsA01\t2-78,187-208"),
            ("10gsA01", [(2, 78), (187, 208)]),
        )
        self.assertIsNone(parse_cath_boundary_line("# comment"))

    def test_map_seqres_range(self) -> None:
        segments = [SiftsSegment("P00963", 1, 330, 10, 339)]
        self.assertEqual(map_seqres_range(4, 9, segments), [("P00963", 13, 18)])

    def test_pick_cath_domain(self) -> None:
        boundaries = {"12asA01": [(1, 100)], "12asA02": [(101, 300)]}
        chosen = pick_cath_domain(["12asA01", "12asA02"], boundaries, "X" * 100)
        self.assertEqual(chosen, "12asA01")
        self.assertEqual(domain_length(boundaries[chosen]), 100)

    def test_merge_ranges(self) -> None:
        self.assertEqual(merge_ranges([(1, 5), (6, 9), (20, 22)]), [(1, 9), (20, 22)])

    def test_residue_sequences_from_pdb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mini.pdb"
            path.write_text(
                "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
                "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
                "ATOM      3  CA  GLY A   2       0.000   0.000   0.000  1.00  0.00           C\n"
            )
            residues = residue_sequences(path)
            sequence = crop_sequence(residues, [(1, 2)])
            self.assertEqual(sequence, "AG")


if __name__ == "__main__":
    unittest.main()