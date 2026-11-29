import json
from pathlib import Path

import pytest

from build_manifest import records_from_dataset, repo_root


@pytest.fixture(scope="module")
def manifest_records():
    root = repo_root()
    if not (root / "raw" / "subsample.json").exists():
        pytest.skip("raw subsample not present")
    return records_from_dataset(root)


def test_manifest_row_count(manifest_records):
    assert len(manifest_records) == 86


def test_manifest_schema(manifest_records):
    for row in manifest_records:
        assert set(row) == {"domain_id", "split", "uniprot", "sequence", "ranges"}
        assert row["split"] in {"train", "val", "test"}
        assert row["ranges"]
        assert all(len(pair) == 2 for pair in row["ranges"])


def test_manifest_matches_subsample_ids(manifest_records):
    import json as json_mod

    subsample = json_mod.loads(
        (repo_root() / "raw" / "subsample.json").read_text()
    )
    all_names = set()
    for partition in subsample["names"].values():
        all_names.update(partition)
    assert {row["domain_id"] for row in manifest_records} <= all_names