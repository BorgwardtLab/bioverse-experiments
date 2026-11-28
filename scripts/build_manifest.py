"""Release D_AFCATH and write dataset_manifest.jsonl.

Run with BIOVERSE_RAWDATA_ROOT pointed at the task repository's ``raw/``
directory and BIOVERSE_DATASET_ROOT pointed at a scratch directory, e.g.::

    BIOVERSE_RAWDATA_ROOT=$(pwd)/raw \
    BIOVERSE_DATASET_ROOT=/tmp/bioverse_scratch/datasets \
    python3 scripts/build_manifest.py
"""

from __future__ import annotations

import json
from pathlib import Path

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import config

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "dataset_manifest.jsonl"


def main() -> None:
    config.workers = 1
    dataset = DatasetFactory("D_AFCATH")

    split = dataset.split
    split_key = split.default
    split_codes = split.data[split_key]
    split_names = split.names[split_key]

    rows = []
    offset = 0
    for shard in dataset.shards:
        names = scene_values(shard.data["molecule_id"])
        uniprots = scene_values(shard.data["molecule_uniprot"])
        ranges_text = scene_values(shard.data["molecule_ranges"])
        sequences = scene_sequences(shard.data["residue_label"])

        for i in range(len(shard)):
            partition = split_names[int(split_codes[offset + i])]
            rows.append(
                {
                    "domain_id": str(names[i]),
                    "split": partition,
                    "uniprot": str(uniprots[i]),
                    "sequence": sequences[i],
                    "ranges": [list(pair) for pair in parse_ranges(ranges_text[i])],
                }
            )
        offset += len(shard)

    with open(OUT_PATH, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")
    skipped = dataset.assets.get("skipped", {})
    for reason, names in skipped.items():
        print(f"Dropped {len(names)} chains ({reason}): {sorted(names)}")


if __name__ == "__main__":
    main()
