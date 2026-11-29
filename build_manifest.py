#!/usr/bin/env python3
"""Build dataset_manifest.jsonl using Bioverse adapter + transform pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from bioverse.data import Assets
from bioverse.factory import TransformFactory
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import load

REPO_ROOT = Path(__file__).resolve().parent


def configure_raw_path(root: Path) -> Path:
    raw = root / "raw"
    os.environ["BIOVERSE_RAWDATA_ROOT"] = str(raw)
    # Import after env so config picks up the staged raw tree.
    from bioverse.utilities import config

    config.raw_path = raw
    return raw


def load_adapter():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from adapters.local_protein_inv_bench import LocalProteinInvBenchAdapter

    return LocalProteinInvBenchAdapter


def run_pipeline(root: Path):
    configure_raw_path(root)
    cfg = load(root / "datasets" / "D_INVC42_AF.yaml")
    adapter = load_adapter()
    transforms = TransformFactory(cfg["transforms"])
    kwargs = next(iter(cfg["adapter"].values()))
    batches, split, assets = adapter.download(**kwargs)
    return transforms(batches, split, assets)


def manifest_rows(batches, split) -> list[dict]:
    split_key = split.default
    label_names = split.names[split_key]
    label_indices = np.asarray(split.data[split_key])

    rows: list[dict] = []
    offset = 0
    for batch in batches:
        names = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        range_texts = scene_values(batch.data["molecule_ranges"])
        sequences = scene_sequences(batch.data["residue_label"])
        for index, name in enumerate(names):
            global_index = offset + index
            rows.append(
                {
                    "domain_id": str(name),
                    "split": label_names[int(label_indices[global_index])],
                    "uniprot": str(uniprots[index]),
                    "sequence": str(sequences[index]),
                    "ranges": [
                        [int(start), int(end)]
                        for start, end in parse_ranges(range_texts[index])
                    ],
                }
            )
        offset += len(names)
    return rows


def write_manifest(rows: list[dict], output: Path) -> None:
    with output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def build_manifest(root: Path | None = None, output: Path | None = None) -> list[dict]:
    base = REPO_ROOT if root is None else Path(root)
    batches, split, _assets = run_pipeline(base)
    batches = list(batches)
    rows = manifest_rows(batches, split)
    destination = output or (base / "dataset_manifest.jsonl")
    write_manifest(rows, destination)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build ProteinInvBench CATH 4.2 manifest on AlphaFold via Bioverse."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Task repository root (default: directory containing this script).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: <root>/dataset_manifest.jsonl).",
    )
    args = parser.parse_args(argv)
    rows = build_manifest(args.root, args.output)
    print(f"Wrote {len(rows)} records to {args.output or args.root / 'dataset_manifest.jsonl'}")


if __name__ == "__main__":
    main()