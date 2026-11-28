from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def main() -> None:
    task_root = Path(__file__).resolve().parent
    temp_root = Path(tempfile.mkdtemp(prefix="bioverse-build-", dir=task_root))
    try:
        os.environ["BIOVERSE_ROOT"] = str(temp_root)
        os.environ["BIOVERSE_RAWDATA_ROOT"] = str(task_root / "raw")
        os.environ["BIOVERSE_DATASET_ROOT"] = str(temp_root / "datasets")
        os.chdir(task_root)

        sys.path.insert(0, str(task_root))
        sys.path.insert(0, str(task_root.parent / "bioverse"))

        from bioverse.factory import DatasetFactory
        from bioverse.transforms.scene_columns import (
            parse_ranges,
            scene_sequences,
            scene_values,
            split_labels,
        )

        dataset = DatasetFactory(task_root / "afcath_manifest.yaml")
        _split_key, labels = split_labels(dataset.split)
        rows = []
        seen_ids = set()
        offset = 0
        for batch in dataset.shards:
            batch_ids = scene_values(batch.data["molecule_id"])
            batch_uniprots = scene_values(batch.data["molecule_uniprot"])
            batch_ranges = scene_values(batch.data["molecule_ranges"])
            batch_sequences = scene_sequences(batch.data["residue_label"])
            batch_labels = labels[offset : offset + len(batch)]
            offset += len(batch)
            for domain_id, split, uniprot, range_text, sequence in zip(
                batch_ids, batch_labels, batch_uniprots, batch_ranges, batch_sequences
            ):
                if domain_id in seen_ids:
                    raise ValueError(f"Duplicate domain_id in manifest: {domain_id}")
                seen_ids.add(domain_id)
                rows.append(
                    {
                        "domain_id": str(domain_id),
                        "split": str(split),
                        "uniprot": str(uniprot),
                        "sequence": str(sequence),
                        "ranges": [list(pair) for pair in parse_ranges(range_text)],
                    }
                )

        if offset != len(labels):
            raise ValueError(f"Split has {len(labels)} entries but wrote {offset} scenes")

        manifest_path = task_root / "dataset_manifest.jsonl"
        with manifest_path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
