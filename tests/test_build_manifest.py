from __future__ import annotations

import json
from pathlib import Path

import pytest

from build_manifest import build_manifest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_build_manifest_record_count(tmp_path):
    output = tmp_path / "dataset_manifest.jsonl"
    rows = build_manifest(REPO, output)
    assert len(rows) == 86
    lines = output.read_text().strip().splitlines()
    assert len(lines) == 86


@pytest.mark.integration
def test_manifest_fields_and_splits(tmp_path):
    output = tmp_path / "dataset_manifest.jsonl"
    rows = build_manifest(REPO, output)
    splits = {row["split"] for row in rows}
    assert splits <= {"train", "val", "test"}
    for row in rows:
        assert row["domain_id"]
        assert row["uniprot"]
        assert row["sequence"]
        assert row["ranges"]
        assert all(len(pair) == 2 for pair in row["ranges"])


@pytest.mark.integration
def test_known_chain_snapshot(tmp_path):
    output = tmp_path / "dataset_manifest.jsonl"
    build_manifest(REPO, output)
    by_id = {
        json.loads(line)["domain_id"]: json.loads(line)
        for line in output.read_text().strip().splitlines()
    }
    assert "1ar0.A" in by_id
    row = by_id["1ar0.A"]
    assert row["split"] == "test"
    assert row["uniprot"] == "P61972"
    assert row["ranges"] == [[2, 126]]
    assert len(row["sequence"]) == 125