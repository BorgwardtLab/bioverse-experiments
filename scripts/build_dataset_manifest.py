#!/usr/bin/env python3
"""Build dataset_manifest.jsonl via the Bioverse D_AFCATH adapter and transform chain."""

from __future__ import annotations

import argparse
import json
import os
from importlib import import_module
from pathlib import Path

import awkward as ak

from bioverse.factory import TransformFactory, _load_config
from bioverse.transforms.scene_columns import (
    iter_scenes,
    scene_sequences,
    scene_values,
    split_labels,
    without_scene_axis,
)
from bioverse.utilities import config, rebatch


def repo_root(path: Path | None = None) -> Path:
    return (path or Path.cwd()).resolve()


def configure_bioverse(raw_root: Path, workers: int = 8) -> None:
    os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(raw_root))
    config.raw_path = raw_root
    config.workers = workers


def release_dataset(cfg_path: Path):
    """Run adapter download and offline transforms without materializing shards."""
    cfg = _load_config(cfg_path, "datasets")
    adapter_cfg = cfg["adapter"]
    if isinstance(adapter_cfg, dict):
        adapter_name, adapter_kwargs = next(iter(adapter_cfg.items()))
    else:
        adapter_name, adapter_kwargs = adapter_cfg, {}
    adapter_cls = getattr(import_module("bioverse.adapters"), adapter_name)
    transforms = TransformFactory(cfg.get("transforms", []))
    batches, split, assets = adapter_cls.download(**adapter_kwargs)
    return transforms(batches, split, assets)


def contiguous_ranges(residue_numbers) -> list[list[int]]:
    flat = sorted({int(value) for value in ak.to_list(residue_numbers)})
    if not flat:
        return []
    ranges: list[list[int]] = []
    start = end = flat[0]
    for value in flat[1:]:
        if value == end + 1:
            end = value
        else:
            ranges.append([start, end])
            start = end = value
    ranges.append([start, end])
    return ranges


def manifest_records(
    batches, split
) -> list[dict]:
    _split_key, labels = split_labels(split)
    scenes = list(iter_scenes(batches))
    if len(scenes) != len(labels):
        raise RuntimeError(
            f"Split has {len(labels)} scenes but transforms left {len(scenes)}"
        )
    records: list[dict] = []
    for scene, split_name in zip(scenes, labels):
        row = without_scene_axis(scene)
        records.append(
            {
                "domain_id": str(scene_values(scene.data["molecule_id"])[0]),
                "split": split_name,
                "uniprot": str(scene_values(scene.data["molecule_uniprot"])[0]),
                "sequence": scene_sequences(scene.data["residue_label"])[0],
                "ranges": contiguous_ranges(row["residue_number"][0, 0, 0]),
            }
        )
    return records


def build_manifest(root: Path | None = None) -> list[dict]:
    base = repo_root(root)
    raw = base / "raw"
    configure_bioverse(raw)
    cfg_path = base / "datasets" / "D_AFCATH.yaml"
    batches, split, _assets = release_dataset(cfg_path)
    batch_list = list(batches)
    batches = rebatch(iter(batch_list))
    return manifest_records(batches, split)


def write_manifest(records: list[dict], output: Path) -> None:
    with output.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build ProteinInvBench CATH 4.2 manifest on AlphaFold (Bioverse)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL (default: <root>/dataset_manifest.jsonl).",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    base = repo_root(args.root)
    configure_bioverse(base / "raw", workers=args.workers)
    output = args.output or (base / "dataset_manifest.jsonl")
    records = build_manifest(base)
    write_manifest(records, output)
    print(f"Wrote {len(records)} records to {output}")


if __name__ == "__main__":
    main()