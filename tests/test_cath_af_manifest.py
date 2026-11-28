import json
import tempfile
import unittest
from pathlib import Path

from cath_af_manifest.alphafold_source import AlphaFoldSource
from cath_af_manifest.cath_boundaries import load_cath_boundaries
from cath_af_manifest.manifest import _to_contiguous_ranges, build_manifest
from cath_af_manifest.pdb_struct import parse_seqres_sequence
from cath_af_manifest.sifts import load_sifts_mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "raw"
CHAIN_SET_PATH = RAW_ROOT / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
SPLITS_PATH = RAW_ROOT / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
SIFTS_PATH = RAW_ROOT / "SIFTS" / "pdb_chain_uniprot.csv"
CATH_BOUNDARIES_PATH = (
    RAW_ROOT / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
)
V4_DIR = RAW_ROOT / "AlphaFoldDB" / "v4" / "swissprot_pdb"
API_CACHE_DIR = RAW_ROOT / "AlphaFoldDB" / "api"


class ContiguousRangesTest(unittest.TestCase):
    def test_merges_adjacent_positions(self):
        self.assertEqual(_to_contiguous_ranges([1, 2, 3, 5, 6, 9]), [(1, 3), (5, 6), (9, 9)])

    def test_empty_input(self):
        self.assertEqual(_to_contiguous_ranges([]), [])


class SiftsTest(unittest.TestCase):
    def test_known_affine_mapping(self):
        mapping = load_sifts_mapping(SIFTS_PATH)
        segment_mapping = mapping[("1a22", "A")]
        self.assertEqual(segment_mapping.primary_accession(), "P01241")
        self.assertEqual(segment_mapping.to_uniprot(1, "P01241"), 27)
        self.assertEqual(segment_mapping.to_uniprot(191, "P01241"), 217)

    def test_position_outside_segment_returns_none(self):
        mapping = load_sifts_mapping(SIFTS_PATH)
        segment_mapping = mapping[("4n21", "E")]
        self.assertIsNone(segment_mapping.to_uniprot(1, "J7H5L9"))
        self.assertEqual(segment_mapping.to_uniprot(36, "J7H5L9"), 257)


class CathBoundariesTest(unittest.TestCase):
    def test_multi_domain_chain_union(self):
        boundaries = load_cath_boundaries(CATH_BOUNDARIES_PATH)
        self.assertEqual(boundaries.domains_for_chain("1bek", "A"), ["1bekA01", "1bekA02"])
        positions = boundaries.seqres_positions_for_chain("1bek", "A")
        self.assertEqual(positions, list(range(1, 292)))

    def test_single_domain_chain(self):
        boundaries = load_cath_boundaries(CATH_BOUNDARIES_PATH)
        self.assertEqual(boundaries.domains_for_chain("1a22", "A"), ["1a22A00"])


class PdbStructTest(unittest.TestCase):
    def test_parses_local_gzipped_structure(self):
        import gzip

        path = V4_DIR / "AF-P00138-F1-model_v4.pdb.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            text = handle.read()
        sequence = parse_seqres_sequence(text)
        self.assertEqual(len(sequence), 127)
        self.assertTrue(sequence.startswith("QFAKPEDAVKYRQSALTLMASHFGRMTPVVKG"))


class BuildManifestTest(unittest.TestCase):
    def test_offline_build_matches_expected_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = AlphaFoldSource(
                v4_dir=V4_DIR,
                api_cache_dir=API_CACHE_DIR,
                fetch_cache_dir=Path(tmp),
                allow_network=False,
            )
            rows, stats = build_manifest(
                chain_set_path=CHAIN_SET_PATH,
                splits_path=SPLITS_PATH,
                sifts_path=SIFTS_PATH,
                cath_boundaries_path=CATH_BOUNDARIES_PATH,
                alphafold_source=source,
            )

        self.assertEqual(stats.total_chains, 80)
        self.assertEqual(stats.dropped_no_domain, 0)
        self.assertEqual(stats.dropped_no_uniprot, 4)
        self.assertEqual(stats.dropped_no_structure, 8)
        self.assertEqual(stats.kept, 68)
        self.assertEqual(len(rows), 68)

        for row in rows:
            record = row.to_json_dict()
            self.assertEqual(set(record), {"domain_id", "split", "uniprot", "sequence", "ranges"})
            self.assertIn(record["split"], {"train", "val", "test"})
            total_len = sum(end - start + 1 for start, end in record["ranges"])
            self.assertEqual(total_len, len(record["sequence"]))
            for start, end in record["ranges"]:
                self.assertLessEqual(start, end)

    def test_multi_domain_chain_merges_into_one_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = AlphaFoldSource(
                v4_dir=V4_DIR,
                api_cache_dir=API_CACHE_DIR,
                fetch_cache_dir=Path(tmp),
                allow_network=False,
            )
            rows, _ = build_manifest(
                chain_set_path=CHAIN_SET_PATH,
                splits_path=SPLITS_PATH,
                sifts_path=SIFTS_PATH,
                cath_boundaries_path=CATH_BOUNDARIES_PATH,
                alphafold_source=source,
            )
        by_id = {r.domain_id: r for r in rows}
        self.assertEqual(by_id["1bek.A"].ranges, [(71, 361)])
        self.assertEqual(len(by_id["1bek.A"].sequence), 291)


if __name__ == "__main__":
    unittest.main()
