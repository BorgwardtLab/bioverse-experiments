#!/usr/bin/env python3
"""Materialize D_AFCATH and write dataset_manifest.jsonl for the task subsample."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault(
    "BIOVERSE_RAWDATA_ROOT",
    str(Path(__file__).resolve().parent / "raw"),
)

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.factory import TransformFactory, _load_config
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import config

config.workers = 1

cfg = _load_config("D_AFCATH", "datasets")
# Row order is unspecified in the manifest; omit ShuffleWithinSplit to save memory.
transform_steps = [
    step
    for step in cfg["transforms"]
    if not (isinstance(step, dict) and "ShuffleWithinSplit" in step)
]
batches, split, assets = ProteinInvBenchAdapter.download(
    sort=cfg["adapter"]["ProteinInvBenchAdapter"]["sort"]
)
pipeline = TransformFactory(transform_steps)
batches, split, assets = pipeline(batches, split, assets)

split_col = "ProteinInvBench_scene_split"
split_names = split.names[split_col]
split_codes = split.data[split_col]

rows = []
scene_index = 0
for batch in batches:
    ids = scene_values(batch.data["molecule_id"])
    uniprots = scene_values(batch.data["molecule_uniprot"])
    range_texts = scene_values(batch.data["molecule_ranges"])
    sequences = scene_sequences(batch.data["residue_label"])
    for i in range(len(ids)):
        code = split_codes[scene_index]
        sp = split_names[int(code)]
        scene_index += 1
        ranges = parse_ranges(range_texts[i])
        rows.append(
            {
                "domain_id": ids[i],
                "split": sp,
                "uniprot": uniprots[i],
                "sequence": sequences[i],
                "ranges": [[int(a), int(b)] for a, b in ranges],
            }
        )

out = Path(__file__).resolve().parent / "dataset_manifest.jsonl"
with open(out, "w") as handle:
    for row in rows:
        handle.write(json.dumps(row) + "\n")

print(
    f"wrote {len(rows)} rows to {out}",
    "summary:",
    assets.get("mapping_summary"),
    "skipped:",
    assets.get("skipped"),
)