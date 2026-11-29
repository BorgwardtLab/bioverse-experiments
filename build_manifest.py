"""Build dataset_manifest.jsonl for the ProteinInvBench CATH 4.2 / AlphaFold dataset.

Releases the ``D_CATH42AF`` dataset (see ``configs/D_CATH42AF.yaml``): the
``ProteinInvBenchAdapter`` followed by the ``ResolveCathDomain``,
``ProjectRangesThroughSifts``, ``AttachAlphaFoldStructure``,
``ReplaceWithStructureFile``, and ``CropResiduesToRanges`` transform chain.
Then flattens the released shards into ``dataset_manifest.jsonl`` at the repo
root, one JSON object per ProteinInvBench chain that survived the pipeline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# Point bioverse at this repo's raw/ as the only input, and keep released
# shards local to the repo rather than under the default ~/.bioverse.
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(REPO_ROOT / "raw"))
os.environ.setdefault("BIOVERSE_ROOT", str(REPO_ROOT / ".bioverse"))
os.environ.setdefault("BIOVERSE_DATASET_ROOT", str(REPO_ROOT / ".bioverse" / "datasets"))

from bioverse.factory import DatasetFactory  # noqa: E402
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "D_CATH42AF.yaml"
MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"


def build_rows(dataset) -> list[dict]:
    split = dataset.split
    split_key = split.default
    partition_names = split.names[split_key]
    codes = split.data[split_key]

    rows: list[dict] = []
    scene_index = 0
    for shard in dataset.shards:
        domain_ids = scene_values(shard.data["molecule_id"])
        uniprots = scene_values(shard.data["molecule_uniprot"])
        range_text = scene_values(shard.data["molecule_ranges"])
        sequences = scene_sequences(shard.data["residue_label"])
        for domain_id, uniprot, ranges, sequence in zip(
            domain_ids, uniprots, range_text, sequences
        ):
            partition = partition_names[int(codes[scene_index])]
            rows.append(
                {
                    "domain_id": str(domain_id),
                    "split": partition,
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": [list(pair) for pair in parse_ranges(ranges)],
                }
            )
            scene_index += 1
    if scene_index != len(codes):
        raise ValueError(
            f"Read {scene_index} scenes but the split has {len(codes)} entries"
        )
    return rows


def main() -> None:
    dataset = DatasetFactory(str(CONFIG_PATH))
    rows = build_rows(dataset)
    with open(MANIFEST_PATH, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")
    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")
    skipped = dataset.assets.get("skipped", {})
    for reason, names in skipped.items():
        print(f"Dropped {len(names)} chains ({reason}): {sorted(names)}")


if __name__ == "__main__":
    main()
