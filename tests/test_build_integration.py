"""Integration test: build the manifest from the shipped raw/ fixture.

These tests exercise the full pipeline end-to-end against the real,
80-chain raw/ subsample checked into this repository, with live AlphaFold
API fetching disabled (every chain that can be resolved at all is already
resolvable from the files shipped in raw/).
"""

from pathlib import Path

import pytest

from cath_af_manifest.build import build_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "raw"


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    cache_dir = tmp_path_factory.mktemp("af_cache")
    return build_manifest(raw_dir=RAW_DIR, fetch_cache_dir=cache_dir, allow_fetch=False)


def test_total_chain_count_matches_shipped_subsample(result):
    assert result.total_chains == 80


def test_expected_number_of_rows_survive(result):
    # 8 chains have no AlphaFold structure anywhere (locally or via the
    # live API), 4 chains have no SIFTS row at all, and one chain (4wcj.A)
    # has a SIFTS row whose SEQRES/UniProt spans disagree in length and so
    # cannot be trusted for a linear projection.
    assert len(result.rows) == 67
    assert len(result.dropped) == 13


def test_no_duplicate_domain_ids(result):
    domain_ids = [row.domain_id for row in result.rows]
    assert len(domain_ids) == len(set(domain_ids))


def test_split_values_are_renamed(result):
    splits = {row.split for row in result.rows}
    assert splits <= {"train", "val", "test"}
    assert "validation" not in splits


def test_sequence_length_matches_ranges(result):
    for row in result.rows:
        covered = sum(end - start + 1 for start, end in row.ranges)
        assert covered == len(row.sequence), row.domain_id


def test_ranges_are_sorted_and_non_overlapping(result):
    for row in result.rows:
        for (s1, e1), (s2, e2) in zip(row.ranges, row.ranges[1:]):
            assert e1 < s2, row.domain_id


def test_known_single_segment_chain(result):
    by_id = {row.domain_id: row for row in result.rows}
    row = by_id["1a22.A"]
    assert row.uniprot == "P01241"
    assert row.ranges == [(27, 217)]
    assert len(row.sequence) == 191


def test_known_multi_segment_chain(result):
    by_id = {row.domain_id: row for row in result.rows}
    row = by_id["1kzl.A"]
    assert row.uniprot == "Q9Y7P0"
    assert row.ranges == [(1, 89), (102, 202)]


def test_multi_domain_chain_merges_into_single_contiguous_range(result):
    # 1bek.A has two CATH domains (1bekA01, 1bekA02) whose SEQRES
    # boundaries union to the full, contiguous 1-291 chain span.
    by_id = {row.domain_id: row for row in result.rows}
    row = by_id["1bek.A"]
    assert row.ranges == [(71, 361)]
    assert len(row.sequence) == 291


def test_known_drops_have_expected_reasons(result):
    assert result.dropped["4wcj.A"] == "no_uniprot_accession"
    for name in ("3o6n.A", "3vbi.A", "4n3p.A", "5i5p.A"):
        assert result.dropped[name] == "no_uniprot_accession"
    for name, accession in (
        ("1g3n.C", "Q98147"),
        ("2gtt.J", "P0DOF3"),
        ("2pnl.A", "A1XQQ8"),
        ("3on9.A", "Q7TDW8"),
        ("3txs.C", "Q6U9F0"),
        ("3uxu.A", "P20214"),
        ("4d05.B", "A0ACD6BAT9"),
        ("4n21.E", "J7H5L9"),
    ):
        assert result.dropped[name] == f"no_alphafold_structure:{accession}"
