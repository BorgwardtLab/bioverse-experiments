#!/usr/bin/env python3
"""Materialize D_AFCATH from local raw/ inputs and write dataset_manifest.jsonl."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(ROOT / "raw"))
os.environ.setdefault("BIOVERSE_DATASET_ROOT", str(ROOT / ".datasets"))

import awkward as ak

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import iter_scenes, scene_sequences, scene_values


def contiguous_ranges(residue_numbers: list[int]) -> list[list[int]]:
    if not residue_numbers:
        return []
    ordered = sorted(int(value) for value in residue_numbers)
    ranges: list[list[int]] = []
    start = end = ordered[0]
    for value in ordered[1:]:
        if value == end + 1:
            end = value
            continue
        ranges.append([start, end])
        start = end = value
    ranges.append([start, end])
    return ranges


def scene_residue_numbers(scene) -> list[int]:
    numbers = scene.data["residue_number"][0, 0, 0]
    flat = ak.to_numpy(ak.flatten(numbers))
    return [int(value) for value in flat]


def main() -> int:
    dataset = DatasetFactory("D_AFCATH")
    split_key = dataset.split.default
    codes = dataset.split.data[split_key]
    partition_names = dataset.split.names[split_key]

    rows = []
    scene_index = 0
    for batch in dataset.shards:
        for scene in iter_scenes([batch]):
            partition = partition_names[int(codes[scene_index])]
            scene_index += 1
            domain_id = str(scene_values(scene.data["molecule_id"])[0])
            uniprot = str(scene_values(scene.data["molecule_uniprot"])[0])
            sequence = scene_sequences(scene.data["residue_label"])[0]
            ranges = contiguous_ranges(scene_residue_numbers(scene))
            rows.append(
                {
                    "domain_id": domain_id,
                    "split": partition,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": ranges,
                }
            )

    out = ROOT / "dataset_manifest.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} entries to {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())