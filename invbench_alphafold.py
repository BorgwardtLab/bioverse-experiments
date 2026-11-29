from __future__ import annotations

import json
import sys
from pathlib import Path

import awkward as ak
import numpy as np

ROOT = Path(__file__).resolve().parent
BIOVERSE_REPO = ROOT.parent / "bioverse"
if str(BIOVERSE_REPO) not in sys.path:
    sys.path.insert(0, str(BIOVERSE_REPO))

from bioverse.adapter import Adapter
from bioverse.data import Assets, Split
from bioverse.factory import DatasetFactory
from bioverse.transforms import (
    AttachAlphaFoldStructure,
    CropResiduesToRanges,
    ProjectRangesThroughSifts,
    ReplaceWithStructureFile,
    ResolveCathDomain,
)
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import IteratorWithLength, batched, config, interleave, load


class LocalProteinInvBenchAdapter(Adapter):
    """Read the fixed ProteinInvBench subsample from ``raw/`` without downloading."""

    @classmethod
    def download(cls, sort: bool = False):
        path = config.raw_path / "ProteinInvBench" / "data" / "cath4.2"
        split_lookup = load(path / "chain_set_splits.json")
        split_lookup = {
            value: split
            for split, values in (
                ("train", split_lookup["train"]),
                ("val", split_lookup["validation"]),
                ("test", split_lookup["test"]),
            )
            for value in values
        }
        proteins = [
            item
            for item in load(path / "chain_set.jsonl")
            if item["name"] in split_lookup
        ]
        split = np.array([split_lookup[item["name"]] for item in proteins], dtype=object)

        if sort:
            order = np.argsort(split)
            proteins = [proteins[index] for index in order]
            split = split[order]

        def generator():
            for item in proteins:
                atom_pos = np.asarray(
                    interleave(
                        item["coords"]["N"],
                        item["coords"]["CA"],
                        item["coords"]["C"],
                        item["coords"]["O"],
                    ),
                    dtype=float,
                )
                atom_label = np.array(["N", "CA", "C", "O"] * len(item["seq"]))
                atom_mask = ~np.any(np.isnan(atom_pos), axis=-1)
                atom_counts = ak.sum(ak.unflatten(atom_mask, 4), axis=-1)
                residue_label = list(item["seq"])
                data = {
                    "molecule_id": [[item["name"]]],
                    "molecule_cath": [[item["CATH"]]],
                    "residue_label": [[[residue_label]]],
                    "atom_pos": [[[ak.unflatten(atom_pos[atom_mask], atom_counts)]]],
                    "atom_label": [[[ak.unflatten(atom_label[atom_mask], atom_counts)]]],
                }
                yield ak.Record(data)

        batches = batched(IteratorWithLength(generator(), len(proteins)))
        return (
            batches,
            Split(
                {"ProteinInvBench_scene_split": split},
                default="ProteinInvBench_scene_split",
            ),
            Assets({}),
        )


def _dataset_config_path() -> Path:
    return ROOT / "D_INVAF42.yaml"


def configure_paths() -> None:
    config.raw_path = ROOT / "raw"
    config.dataset_path = ROOT / ".bioverse" / "datasets"
    config.dataset_path.mkdir(parents=True, exist_ok=True)


def build_dataset():
    configure_paths()
    return DatasetFactory(_dataset_config_path())


def build_manifest(output_path: Path | None = None) -> tuple[Path, dict]:
    dataset = build_dataset()
    split_key = dataset.split.default
    split_codes = np.asarray(dataset.split.data[split_key]).reshape(-1)
    split_names = dataset.split.names[split_key]

    rows = []
    scene_index = 0
    for batch in dataset.shards:
        domain_ids = [str(value) for value in scene_values(batch.data["molecule_id"])]
        uniprots = [
            str(value) for value in scene_values(batch.data["molecule_uniprot"])
        ]
        sequences = scene_sequences(batch.data["residue_label"])
        ranges = [
            [[int(start), int(end)] for start, end in parse_ranges(value)]
            for value in scene_values(batch.data["molecule_ranges"])
        ]
        for domain_id, uniprot, sequence, range_pairs in zip(
            domain_ids, uniprots, sequences, ranges
        ):
            rows.append(
                {
                    "domain_id": domain_id,
                    "split": split_names[int(split_codes[scene_index])],
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": range_pairs,
                }
            )
            scene_index += 1

    output_path = output_path or (ROOT / "dataset_manifest.jsonl")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    stats = {
        "kept": len(rows),
        "skipped": dict(dataset.assets.get("skipped", {})),
        "mapped_local": int(dataset.assets.get("mapped_local", 0)),
        "mapped_api": int(dataset.assets.get("mapped_api", 0)),
    }
    return output_path, stats


def main() -> None:
    output_path, stats = build_manifest()
    print(json.dumps({"output": str(output_path), **stats}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
