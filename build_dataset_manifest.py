#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _bioverse_root(root: Path) -> Path:
    return root.parent / "bioverse"


def _load_bioverse(root: Path) -> None:
    sys.path.insert(0, str(_bioverse_root(root)))


def _manifest_rows(dataset):
    from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values

    split_key = dataset.split.default
    split_names = dataset.split.names[split_key]
    split_labels = dataset.split.data[split_key]
    scene_index = 0

    for batch in dataset.shards:
        domain_ids = [str(value) for value in scene_values(batch.data["molecule_id"])]
        uniprots = [str(value) for value in scene_values(batch.data["molecule_uniprot"])]
        ranges = [parse_ranges(value) for value in scene_values(batch.data["molecule_ranges"])]
        sequences = scene_sequences(batch.data["residue_label"])
        for domain_id, uniprot, sequence, range_pairs in zip(
            domain_ids, uniprots, sequences, ranges
        ):
            yield {
                "domain_id": domain_id,
                "split": split_names[int(split_labels[scene_index])],
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": [[int(start), int(end)] for start, end in range_pairs],
            }
            scene_index += 1


def main() -> int:
    root = _repo_root()
    _load_bioverse(root)

    from bioverse.factory import DatasetFactory
    from bioverse.utilities import config

    raw_path = root / "raw"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw input directory: {raw_path}")

    output_path = root / "dataset_manifest.jsonl"

    with tempfile.TemporaryDirectory(prefix="bioverse-afcath-") as temp_root:
        config.raw_path = raw_path
        config.dataset_path = Path(temp_root) / "datasets"
        config.workers = min(int(config.workers), 8)

        dataset = DatasetFactory("D_AFCATH")
        count = 0
        with output_path.open("w", encoding="utf-8") as handle:
            for row in _manifest_rows(dataset):
                handle.write(json.dumps(row) + "\n")
                count += 1

    print(f"Wrote {count} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
