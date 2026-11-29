#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for the 100-chain ProteinInvBench subsample."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(ROOT / "raw"))
os.environ.setdefault("BIOVERSE_DATASET_ROOT", str(ROOT / ".datasets"))

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import (
    parse_ranges,
    scene_sequences,
    scene_values,
)


def main() -> None:
    dataset = DatasetFactory(ROOT / "datasets" / "D_INVC42_AF.yaml")
    split_key = dataset.split.default
    partition_names = dataset.split.names[split_key]
    partition_ids = dataset.split.data[split_key]

    rows = []
    scene_index = 0
    for batch in dataset.shards:
        names = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        sequences = scene_sequences(batch.data["residue_label"])
        range_texts = scene_values(batch.data["molecule_ranges"])
        for name, uniprot, sequence, range_text in zip(
            names, uniprots, sequences, range_texts
        ):
            split = partition_names[int(partition_ids[scene_index])]
            ranges = [[start, end] for start, end in parse_ranges(range_text)]
            rows.append(
                {
                    "domain_id": str(name),
                    "split": split,
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": ranges,
                }
            )
            scene_index += 1

    out = ROOT / "dataset_manifest.jsonl"
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} entries to {out}")


if __name__ == "__main__":
    main()