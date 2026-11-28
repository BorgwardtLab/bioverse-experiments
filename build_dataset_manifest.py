from __future__ import annotations

import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BIOVERSE_REPO = ROOT.parent / "bioverse"


def _import_bioverse():
    try:
        from bioverse.factory import DatasetFactory
        from bioverse.transforms.scene_columns import (
            iter_scenes,
            parse_ranges,
            scene_sequences,
            scene_values,
            split_labels,
        )
        from bioverse.utilities import config
    except ModuleNotFoundError:
        sys.path.insert(0, str(BIOVERSE_REPO))
        from bioverse.factory import DatasetFactory
        from bioverse.transforms.scene_columns import (
            iter_scenes,
            parse_ranges,
            scene_sequences,
            scene_values,
            split_labels,
        )
        from bioverse.utilities import config
    return DatasetFactory, config, iter_scenes, parse_ranges, scene_sequences, scene_values, split_labels


def build_rows():
    (
        DatasetFactory,
        config,
        iter_scenes,
        parse_ranges,
        scene_sequences,
        scene_values,
        split_labels,
    ) = _import_bioverse()

    config.raw_path = ROOT / "raw"
    config.dataset_path = (
        Path(tempfile.gettempdir()) / f"bioverse-afcath-{os.getuid()}" / "datasets"
    )
    config.workers = 1

    os.chdir(ROOT)
    dataset = DatasetFactory(ROOT / "D_AFCATH_SUBSAMPLE.yaml")
    _, split_names = split_labels(dataset.split)

    rows = []
    seen = set()
    for scene, split_name in zip(iter_scenes(dataset.shards), split_names):
        domain_id = str(scene_values(scene.data["molecule_id"])[0])
        uniprot = str(scene_values(scene.data["molecule_uniprot"])[0])
        sequence = scene_sequences(scene.data["residue_label"])[0]
        ranges = [
            [int(start), int(end)]
            for start, end in parse_ranges(scene_values(scene.data["molecule_ranges"])[0])
        ]
        expected_length = sum(end - start + 1 for start, end in ranges)
        if expected_length != len(sequence):
            raise ValueError(
                f"{domain_id} expected {expected_length} residues from ranges but got "
                f"{len(sequence)} in the cropped AlphaFold sequence"
            )
        if domain_id in seen:
            raise ValueError(f"Duplicate manifest row for {domain_id}")
        seen.add(domain_id)
        rows.append(
            {
                "domain_id": domain_id,
                "split": split_name,
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": ranges,
            }
        )

    if len(rows) != 68:
        raise ValueError(f"Expected 68 manifest rows, found {len(rows)}")

    split_counts = Counter(row["split"] for row in rows)
    if split_counts != Counter({"train": 41, "val": 14, "test": 13}):
        raise ValueError(f"Unexpected split counts: {dict(split_counts)}")

    return rows


def write_manifest(rows, path: Path) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    rows = build_rows()
    write_manifest(rows, ROOT / "dataset_manifest.jsonl")
    print(f"Wrote {len(rows)} rows to {ROOT / 'dataset_manifest.jsonl'}")


if __name__ == "__main__":
    main()
