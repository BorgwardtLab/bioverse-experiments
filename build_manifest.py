"""Build dataset_manifest.jsonl from the Bioverse adapter + transform pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import (
    parse_ranges,
    scene_sequences,
    scene_values,
    split_labels,
)
from bioverse.utilities import config


def repo_root(path: Path | None = None) -> Path:
    return path.resolve() if path else Path(__file__).resolve().parent


def configure_bioverse(root: Path) -> None:
    config.raw_path = root / "raw"
    config.dataset_path = root / ".datasets"
    config.workers = min(config.workers, 8)


def records_from_dataset(root: Path):
    configure_bioverse(root)
    dataset = DatasetFactory(root / "datasets" / "D_INVC42_AF.yaml")
    _split_key, labels = split_labels(dataset.split)
    scene_index = 0
    records = []
    for shard in dataset.shards:
        names = scene_values(shard.data["molecule_id"])
        uniprots = scene_values(shard.data["molecule_uniprot"])
        range_texts = scene_values(shard.data["molecule_ranges"])
        sequences = scene_sequences(shard.data["residue_label"])
        for name, uniprot, ranges_text, sequence in zip(
            names, uniprots, range_texts, sequences
        ):
            split = labels[scene_index]
            scene_index += 1
            ranges = [[start, end] for start, end in parse_ranges(ranges_text)]
            records.append(
                {
                    "domain_id": str(name),
                    "split": split,
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": ranges,
                }
            )
    return records


def write_manifest(records: list[dict], output: Path) -> None:
    with output.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Release D_INVC42_AF and write dataset_manifest.jsonl."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Task repository root (defaults to this script's directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (defaults to <root>/dataset_manifest.jsonl).",
    )
    args = parser.parse_args(argv)
    root = repo_root(args.root)
    output = args.output or (root / "dataset_manifest.jsonl")
    records = records_from_dataset(root)
    write_manifest(records, output)
    print(f"Wrote {len(records)} rows to {output}")


if __name__ == "__main__":
    main()