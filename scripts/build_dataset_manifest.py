#!/usr/bin/env python3
"""Build dataset_manifest.jsonl from the ProteinInvBench CATH 4.2 AlphaFold pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from bioverse.factory import TransformFactory, _load_module
from bioverse.transforms.scene_columns import (
    parse_ranges,
    scene_sequences,
    scene_values,
    split_labels,
)
from bioverse.utilities import config


def repo_root(start: Path | None = None) -> Path:
    start = start or Path.cwd()
    for candidate in (start, *start.parents):
        if (candidate / "raw" / "ProteinInvBench").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root (expected raw/ProteinInvBench).")


def load_dataset_config(path: Path) -> dict:
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    cfg["name"] = path.stem
    return cfg


def run_pipeline(cfg: dict, raw_path: Path):
    config.raw_path = raw_path
    if isinstance(cfg["adapter"], dict):
        adapter_name, adapter_kwargs = next(iter(cfg["adapter"].items()))
    else:
        adapter_name, adapter_kwargs = cfg["adapter"], {}
    adapter = _load_module(adapter_name, "adapters")
    batches, split, assets = adapter.download(**(adapter_kwargs or {}))
    pipeline = TransformFactory(cfg.get("transforms", []))
    return pipeline(batches, split, assets)


def manifest_rows(batches, split) -> list[dict]:
    _key, labels = split_labels(split)
    rows: list[dict] = []
    index = 0
    for batch in batches:
        ids = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        range_text = scene_values(batch.data["molecule_ranges"])
        sequences = scene_sequences(batch.data["residue_label"])
        for domain_id, uniprot, ranges_text, sequence in zip(
            ids, uniprots, range_text, sequences
        ):
            rows.append(
                {
                    "domain_id": domain_id,
                    "split": labels[index],
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": [
                        [int(start), int(end)]
                        for start, end in parse_ranges(ranges_text)
                    ],
                }
            )
            index += 1
    if index != len(labels):
        raise RuntimeError(
            f"Split has {len(labels)} labels but produced {index} manifest rows"
        )
    return rows


def write_manifest(rows: list[dict], output: Path) -> None:
    with output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build ProteinInvBench CATH 4.2 AlphaFold dataset manifest."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset YAML (default: <root>/datasets/D_PIACAF.yaml).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root (default: discover from cwd).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL (default: <root>/dataset_manifest.jsonl).",
    )
    args = parser.parse_args(argv)
    root = repo_root(args.root)
    dataset_path = args.dataset or (root / "datasets" / "D_PIACAF.yaml")
    output = args.output or (root / "dataset_manifest.jsonl")

    cfg = load_dataset_config(dataset_path)
    batches, split, assets = run_pipeline(cfg, root / "raw")
    rows = manifest_rows(batches, split)
    write_manifest(rows, output)
    print(
        f"Wrote {len(rows)} entries to {output} "
        f"(skipped reasons: {list((assets.get('skipped') or {}).keys())})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())