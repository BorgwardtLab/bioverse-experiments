from __future__ import annotations

import json
from pathlib import Path

from scripts.build_dataset_manifest import build_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_schema_and_splits() -> None:
    records = build_manifest(ROOT)
    assert records, "expected at least one manifest row"

    by_id = {row["domain_id"]: row for row in records}
    subsample = json.loads((ROOT / "raw" / "subsample.json").read_text())
    expected_names = set(subsample["names"]["train"])
    expected_names |= set(subsample["names"]["validation"])
    expected_names |= set(subsample["names"]["test"])

    assert set(by_id).issubset(expected_names)

    for row in records:
        assert set(row) == {"domain_id", "split", "uniprot", "sequence", "ranges"}
        assert row["split"] in {"train", "val", "test"}
        assert row["sequence"]
        assert row["uniprot"]
        for start, end in row["ranges"]:
            assert start <= end
        assert len(row["sequence"]) == sum(end - start + 1 for start, end in row["ranges"])

    counts = {"train": 0, "val": 0, "test": 0}
    for row in records:
        counts[row["split"]] += 1
    assert counts["train"] + counts["val"] + counts["test"] == len(records)


def test_write_manifest_jsonl(tmp_path: Path) -> None:
    records = build_manifest(ROOT)
    out = tmp_path / "dataset_manifest.jsonl"
    write_manifest(records, out)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == len(records)
    for line in lines:
        obj = json.loads(line)
        assert "domain_id" in obj