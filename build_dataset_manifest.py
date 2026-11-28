#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BIOVERSE_REPO = ROOT.parent / "bioverse"
if str(BIOVERSE_REPO) not in sys.path:
    sys.path.insert(0, str(BIOVERSE_REPO))

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import config


DATASET_CONFIG = ROOT / "afcath_manifest_dataset.yaml"
OUTPUT_PATH = ROOT / "dataset_manifest.jsonl"


def build_rows():
    config.raw_path = ROOT / "raw"
    config.dataset_path = ROOT / ".bioverse"
    config.workers = 1

    dataset = DatasetFactory(DATASET_CONFIG)
    rows = []
    split_names = dataset.split.names[dataset.split.default]
    split_codes = dataset.split.data[dataset.split.default]
    split_labels = [split_names[int(code)] for code in split_codes]
    label_iter = iter(split_labels)

    for batch in dataset.shards:
        domain_ids = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        sequences = scene_sequences(batch.data["residue_label"])
        ranges = [parse_ranges(value) for value in scene_values(batch.data["molecule_ranges"])]
        for domain_id, uniprot, sequence, residue_ranges in zip(
            domain_ids, uniprots, sequences, ranges
        ):
            expected_length = sum(end - start + 1 for start, end in residue_ranges)
            if expected_length != len(sequence):
                raise ValueError(
                    f"{domain_id} expected {expected_length} residues from {residue_ranges}, "
                    f"but cropped sequence has length {len(sequence)}"
                )
            rows.append(
                {
                    "domain_id": str(domain_id),
                    "split": next(label_iter),
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": [[int(start), int(end)] for start, end in residue_ranges],
                }
            )

    rows.sort(key=lambda row: (row["split"], row["domain_id"]))
    return rows


def main() -> None:
    rows = build_rows()
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
