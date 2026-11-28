#!/usr/bin/env python3
"""Materialize D_AFCATH from local raw/ and write dataset_manifest.jsonl."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import awkward as ak

REPO_ROOT = Path(__file__).resolve().parent
RAW_ROOT = REPO_ROOT / "raw"
MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"


def _configure_bioverse() -> Path:
    dataset_root = REPO_ROOT / ".bioverse" / "datasets"
    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    dataset_root.mkdir(parents=True)
    os.environ["BIOVERSE_RAWDATA_ROOT"] = str(RAW_ROOT)
    os.environ["BIOVERSE_DATASET_ROOT"] = str(dataset_root)
    return dataset_root


def _scene_sequence(residue_label) -> str:
    chars: list[str] = []

    def walk(value):
        if isinstance(value, list):
            for child in value:
                walk(child)
        elif value is not None:
            chars.append(str(value))

    walk(ak.to_list(residue_label)[0])
    return "".join(chars)


def _parse_ranges(text: str) -> list[list[int]]:
    text = (text or "").strip()
    if not text:
        return []
    return [
        [int(start), int(end)]
        for part in text.split(",")
        for start, _, end in [part.partition("-")]
    ]


def build_manifest() -> list[dict]:
    _configure_bioverse()
    from bioverse.factory import DatasetFactory
    from bioverse.transforms.scene_columns import scene_values

    dataset = DatasetFactory("D_AFCATH")
    split_key = dataset.split.default
    label_names = dataset.split.names[split_key]
    labels = dataset.split.data[split_key]

    records: list[dict] = []
    index = 0
    for batch in dataset.shards:
        for scene_offset in range(len(batch)):
            scene = batch[scene_offset : scene_offset + 1]
            domain_id = str(scene_values(scene.data["molecule_id"])[0])
            split = label_names[int(labels[index])]
            uniprot = str(scene_values(scene.data["molecule_uniprot"])[0])
            ranges_text = str(scene_values(scene.data["molecule_ranges"])[0])
            sequence = _scene_sequence(scene.data["residue_label"])
            records.append(
                {
                    "domain_id": domain_id,
                    "split": split,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": _parse_ranges(ranges_text),
                }
            )
            index += 1

    if index != len(labels):
        raise RuntimeError(
            f"Split length {len(labels)} does not match exported scenes {index}"
        )
    return records


def main() -> None:
    records = build_manifest()
    with MANIFEST_PATH.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"Wrote {len(records)} rows to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()