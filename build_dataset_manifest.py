#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for the ProteinInvBench CATH 4.2 subsample."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import awkward as ak
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
BIOVERSE_ROOT = Path(
    os.environ.get("BIOVERSE_REPO", REPO_ROOT.parent / "bioverse")
)

sys.path.insert(0, str(BIOVERSE_ROOT))

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter  # noqa: E402
from bioverse.factory import TransformFactory, _load_config  # noqa: E402
from bioverse.transforms.scene_columns import (  # noqa: E402
    iter_scenes,
    parse_ranges,
    scene_sequences,
    scene_values,
)
from bioverse.utilities import config  # noqa: E402


def merge_residue_ranges(numbers: list[int]) -> list[list[int]]:
    if not numbers:
        return []
    ordered = sorted(int(value) for value in numbers)
    ranges: list[list[int]] = []
    start = ordered[0]
    end = ordered[0]
    for value in ordered[1:]:
        if value == end + 1:
            end = value
        else:
            ranges.append([start, end])
            start = end = value
    ranges.append([start, end])
    return ranges


def main() -> None:
    config.raw_path = REPO_ROOT / "raw"
    config.dataset_path = REPO_ROOT / ".bioverse" / "datasets"
    config.workers = min(config.workers, 8)

    batches, split, assets = ProteinInvBenchAdapter.download(sort=False)

    cfg = _load_config("D_AFCATH", "datasets")
    transforms = [
        step
        for step in TransformFactory(cfg["transforms"]).transforms
        if step.__class__.__name__ != "ShuffleWithinSplit"
    ]
    from bioverse.transform import Compose

    pipeline = Compose(*transforms)
    batches, split, _assets = pipeline(batches, split, assets)

    split_key = split.default
    split_names = split.names[split_key]
    split_codes = np.asarray(split.data[split_key]).reshape(-1)

    rows = []
    for scene_index, scene in enumerate(iter_scenes(batches)):
        code = int(split_codes[scene_index])
        partition = split_names[code]
        name = scene_values(scene.data["molecule_id"])[0]
        uniprot = scene_values(scene.data["molecule_uniprot"])[0]
        range_text = scene_values(scene.data["molecule_ranges"])[0]
        sequence = scene_sequences(scene.data["residue_label"])[0]
        ranges = parse_ranges(range_text)
        if not ranges:
            residue_numbers = ak.to_list(scene.data["residue_number"][0, 0, 0, 0])
            ranges = [
                (start, end) for start, end in merge_residue_ranges(residue_numbers)
            ]
        rows.append(
            {
                "domain_id": str(name),
                "split": partition,
                "uniprot": str(uniprot),
                "sequence": sequence,
                "ranges": [[int(a), int(b)] for a, b in ranges],
            }
        )

    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with out_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(f"Wrote {len(rows)} entries to {out_path}")
    print(f"Skipped: {assets.get('skipped', {})}")


if __name__ == "__main__":
    main()