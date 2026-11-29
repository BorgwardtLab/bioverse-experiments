import unittest

import recreate_afcath_manifest as manifest


class RecreateAfcathManifestTests(unittest.TestCase):
    def test_pick_api_prediction_entry_prefers_covering_fragment(self):
        payload = [
            {"entryId": "AF-foo", "uniprotStart": 1, "uniprotEnd": 23},
            {"entryId": "AF-bar", "uniprotStart": 24, "uniprotEnd": 245},
            {"entryId": "AF-baz", "uniprotStart": 24, "uniprotEnd": 491},
        ]
        entry = manifest.pick_api_prediction_entry(payload, ranges=[[28, 244]])
        self.assertEqual(entry["entryId"], "AF-bar")

    def test_pick_api_prediction_entry_returns_none_when_uncovered(self):
        payload = [{"entryId": "AF-foo", "uniprotStart": 100, "uniprotEnd": 200}]
        entry = manifest.pick_api_prediction_entry(payload, ranges=[[28, 244]])
        self.assertIsNone(entry)

    def test_resolve_mapping_picks_closest_domain_length(self):
        sifts = {
            ("12AS", "A"): [manifest.SiftsSegment("P00963", 1, 330, 1, 330)],
        }
        boundaries = {
            "12asA01": [(1, 100)],
            "12asA02": [(101, 300)],
        }
        self.assertEqual(
            manifest.resolve_invbench_domain_mapping(
                "12as.A", "X" * 100, sifts, boundaries
            ),
            ("P00963", [[1, 100]]),
        )
        self.assertEqual(
            manifest.resolve_invbench_domain_mapping(
                "12as.A", "X" * 200, sifts, boundaries
            ),
            ("P00963", [[101, 300]]),
        )


if __name__ == "__main__":
    unittest.main()
