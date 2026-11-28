from __future__ import annotations

import json
from pathlib import Path

from cath_alphafold_manifest.build import build_manifest, write_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_fixture_manifest() -> None:
    records = build_manifest(ROOT)
    by_id = {r["domain_id"]: r for r in records}
    assert set(by_id) == {"12as.A", "1xyz.A"}

    assert by_id["12as.A"]["split"] == "train"
    assert by_id["12as.A"]["uniprot"] == "P00963"
    assert by_id["12as.A"]["ranges"] == [[1, 9]]
    assert len(by_id["12as.A"]["sequence"]) == 9

    assert by_id["1xyz.A"]["split"] == "val"
    assert by_id["1xyz.A"]["uniprot"] == "P00002"
    assert by_id["1xyz.A"]["ranges"] == [[1, 9]]


def test_write_manifest_jsonl(tmp_path: Path) -> None:
    records = build_manifest(ROOT)
    out = tmp_path / "dataset_manifest.jsonl"
    write_manifest(records, out)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)
        assert set(obj) == {"domain_id", "split", "uniprot", "sequence", "ranges"}