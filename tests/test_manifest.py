"""Tests for the afcath manifest builder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from afcath_manifest.id_mapping import (
    cath_domains_for_chain,
    load_cath_domain_boundaries,
    load_sifts_segments,
    map_seqres_range,
    parse_cath_boundary_line,
    parse_invbench_name,
    pick_cath_domain,
)
from afcath_manifest.build import build_manifest


REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "raw"


def test_parse_invbench_name():
    assert parse_invbench_name("12as.A") == ("12AS", "A")


def test_parse_cath_boundary_line():
    assert parse_cath_boundary_line("12asA00\t4-330") == ("12asA00", [(4, 330)])
    assert parse_cath_boundary_line("10gsA01\t2-78,187-208") == (
        "10gsA01",
        [(2, 78), (187, 208)],
    )
    assert parse_cath_boundary_line("# comment") is None


def test_pick_cath_domain_closest_length():
    boundaries = {
        "12asA01": [(1, 100)],
        "12asA02": [(101, 300)],
    }
    domains = cath_domains_for_chain("12AS", "A", boundaries)
    assert pick_cath_domain(domains, boundaries, "x" * 100) == "12asA01"
    assert pick_cath_domain(domains, boundaries, "x" * 200) == "12asA02"


def test_map_seqres_range_projects_to_uniprot():
    from afcath_manifest.id_mapping import SiftsSegment

    segments = [SiftsSegment("P00963", 1, 330, 10, 339)]
    assert map_seqres_range(4, 9, segments) == [("P00963", 13, 18)]


def test_build_manifest_smoke(tmp_path):
    manifest = tmp_path / "dataset_manifest.jsonl"
    stats = build_manifest(RAW, manifest, use_api=False)
    assert stats["total"] == 80
    assert manifest.exists()
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert all(
        set(r) == {"domain_id", "split", "uniprot", "sequence", "ranges"} for r in rows
    )
    assert all(r["split"] in {"train", "val", "test"} for r in rows)
    assert stats["written"] == len(rows)