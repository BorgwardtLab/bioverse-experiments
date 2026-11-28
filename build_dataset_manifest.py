from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BIOVERSE_REPO = ROOT.parent / "bioverse"
if str(BIOVERSE_REPO) not in sys.path:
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


def build_manifest() -> dict[str, int]:
    os.chdir(ROOT)
    config.raw_path = ROOT / "raw"

    manifest_path = ROOT / "dataset_manifest.jsonl"
    dataset_config = ROOT / "D_AFCATH_SUBSAMPLE.yaml"

    with tempfile.TemporaryDirectory(prefix="bioverse-afcath-") as tmpdir:
        config.dataset_path = Path(tmpdir)
        dataset = DatasetFactory(dataset_config)
        _split_key, labels = split_labels(dataset.split)

        rows = []
        for scene, split in zip(iter_scenes(dataset.shards), labels):
            domain_id = str(scene_values(scene.data["molecule_id"])[0])
            uniprot = str(scene_values(scene.data["molecule_uniprot"])[0])
            sequence = scene_sequences(scene.data["residue_label"])[0]
            ranges = [
                [int(start), int(end)]
                for start, end in parse_ranges(
                    scene_values(scene.data["molecule_ranges"])[0]
                )
            ]
            expected_length = sum(end - start + 1 for start, end in ranges)
            if expected_length != len(sequence):
                raise ValueError(
                    f"{domain_id} expected {expected_length} residues from {ranges}, "
                    f"but crop produced {len(sequence)}"
                )
            rows.append(
                {
                    "domain_id": domain_id,
                    "split": split,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": ranges,
                }
            )

        rows.sort(key=lambda row: (row["split"], row["domain_id"]))
        with manifest_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

        skipped = dataset.assets.get("skipped", {})
        return {
            "rows": len(rows),
            "mapped_local": int(dataset.assets.get("mapped_local", 0)),
            "mapped_api": int(dataset.assets.get("mapped_api", 0)),
            "no_domain": len(skipped.get("no_domain", [])),
            "no_uniprot": len(skipped.get("no_uniprot", [])),
            "no_alphafold": len(skipped.get("no_alphafold", [])),
        }


if __name__ == "__main__":
    print(json.dumps(build_manifest(), indent=2, sort_keys=True))
