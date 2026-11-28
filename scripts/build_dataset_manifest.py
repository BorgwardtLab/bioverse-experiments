#!/usr/bin/env python3
"""Materialize D_AFCATH from local raw data and write dataset_manifest.jsonl."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "raw"
MANIFEST = REPO_ROOT / "dataset_manifest.jsonl"


def main() -> int:
    os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(RAW))
    sys.path.insert(0, str(REPO_ROOT.parent / "bioverse"))

    from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
    from bioverse.factory import TransformFactory
    from bioverse.transforms.scene_columns import (
        iter_scenes,
        parse_ranges,
        scene_sequences,
        scene_values,
    )
    from bioverse.utilities import load

    cfg = load(
        REPO_ROOT.parent / "bioverse" / "bioverse" / "datasets" / "D_AFCATH.yaml"
    )
    transforms = TransformFactory(cfg["transforms"])

    batches, split, _assets = ProteinInvBenchAdapter.download(sort=False)
    batches, split, _assets = transforms(batches, split, _assets)

    split_key = split.default
    labels = [split.names[split_key][index] for index in split.data[split_key]]
    rows = []
    for scene, label in zip(iter_scenes(batches), labels):
        data = scene.data
        name = str(scene_values(data["molecule_id"])[0])
        uniprot = str(scene_values(data["molecule_uniprot"])[0])
        ranges_text = str(scene_values(data["molecule_ranges"])[0])
        sequence = scene_sequences(data["residue_label"])[0]
        ranges = [[start, end] for start, end in parse_ranges(ranges_text)]
        rows.append(
            {
                "domain_id": name,
                "split": label,
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": ranges,
            }
        )

    with MANIFEST.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(f"Wrote {len(rows)} rows to {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())