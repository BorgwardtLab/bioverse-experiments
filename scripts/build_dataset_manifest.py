#!/usr/bin/env python3
"""Materialize D_AFCATH from local raw/ inputs and write dataset_manifest.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import awkward as ak
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def contiguous_ranges(numbers: list[int]) -> list[list[int]]:
    if not numbers:
        return []
    ordered = sorted(int(value) for value in numbers)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=REPO_ROOT / "raw",
        help="Directory containing ProteinInvBench, SIFTS, CATH, and AlphaFoldDB",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "dataset_manifest.jsonl",
        help="Path for the JSONL manifest",
    )
    args = parser.parse_args()

    os.environ["BIOVERSE_RAWDATA_ROOT"] = str(args.raw.resolve())
    os.environ["BIOVERSE_DATASET_ROOT"] = str(REPO_ROOT / ".bioverse_datasets")

    from importlib import import_module

    from bioverse.factory import TransformFactory, _load_config
    from bioverse.transforms.scene_columns import (
        scene_sequences,
        scene_values,
        split_labels,
        without_scene_axis,
    )

    cfg = _load_config("D_AFCATH", "datasets")
    if isinstance(cfg["adapter"], dict):
        adapter_name, adapter_kwargs = next(iter(cfg["adapter"].items()))
    else:
        adapter_name, adapter_kwargs = cfg["adapter"], {}
    adapter_cls = getattr(import_module("bioverse.adapters"), adapter_name)
    batches, split, assets = adapter_cls.download(**(adapter_kwargs or {}))
    transforms = TransformFactory(cfg.get("transforms", []))
    batches, split, assets = transforms(batches, split, assets)

    _key, labels = split_labels(split)
    rows = []
    index = 0
    for batch in batches:
        domain_ids = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        chunk_labels = labels[index : index + len(domain_ids)]
        for scene_index, (domain_id, label, uniprot) in enumerate(
            zip(domain_ids, chunk_labels, uniprots)
        ):
            scene = batch[scene_index : scene_index + 1]
            record = without_scene_axis(scene)
            residue_numbers = np.asarray(
                ak.to_list(record["residue_number"][0, 0, 0]), dtype=int
            )
            sequence = scene_sequences(scene.data["residue_label"])[0]
            rows.append(
                {
                    "domain_id": str(domain_id),
                    "split": str(label),
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": contiguous_ranges(residue_numbers.tolist()),
                }
            )
        index += len(domain_ids)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(f"Wrote {len(rows)} manifest rows to {args.output}")
    summary = assets.get("mapping_summary", {})
    if summary:
        print(json.dumps(summary, indent=2), file=sys.stderr)
    skipped = assets.get("skipped", {})
    if skipped:
        print("Skipped:", {k: len(v) for k, v in skipped.items()}, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())