from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "dataset_manifest.jsonl"


def _load_manifest() -> list[dict]:
    rows = []
    with MANIFEST.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_manifest_shape() -> None:
    rows = _load_manifest()
    assert len(rows) == 68
    assert Counter(row["split"] for row in rows) == Counter(
        train=41, val=14, test=13
    )
    for row in rows:
        assert set(row) == {"domain_id", "split", "uniprot", "sequence", "ranges"}
        span = sum(end - start + 1 for start, end in row["ranges"])
        assert len(row["sequence"]) == span


def test_build_manifest_script() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "build_manifest.py")],
        cwd=ROOT,
        check=True,
    )
    rows = _load_manifest()
    assert len(rows) == 68