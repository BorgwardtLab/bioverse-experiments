from __future__ import annotations

import argparse
import json
import sys
from math import ceil
from pathlib import Path

import awkward as ak
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
BIOVERSE_REPO = REPO_ROOT.parent / "bioverse"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BIOVERSE_REPO) not in sys.path:
    sys.path.insert(0, str(BIOVERSE_REPO))

from bioverse.adapter import Adapter
from bioverse.data import Assets, Batch, Split
from bioverse.transforms import (
    AttachAlphaFoldStructure,
    CropResiduesToRanges,
    ProjectRangesThroughSifts,
    ReplaceWithStructureFile,
    ResolveCathDomain,
)
from bioverse.transforms.scene_columns import (
    iter_scenes,
    parse_ranges,
    scene_sequences,
    scene_values,
    split_from_labels,
)
from bioverse.utilities import IteratorWithLength, config, interleave, load


RAW_ROOT = REPO_ROOT / "raw"
CHAIN_SET = RAW_ROOT / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
CHAIN_SPLITS = RAW_ROOT / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
BATCH_SIZE = 8


class ProteinInvBenchRawAdapter(Adapter):
    """Read the fixed ProteinInvBench subsample from ``raw/`` without downloading."""

    @classmethod
    def download(cls, sort: bool = False):
        split_lookup = _load_split_lookup(CHAIN_SPLITS)
        proteins = [
            item for item in load(CHAIN_SET) if item["name"] in split_lookup
        ]
        split = np.asarray([split_lookup[item["name"]] for item in proteins])

        # Keep adapter output deterministic while preserving the recorded split.
        if sort:
            order = np.argsort(split)
            proteins = [proteins[i] for i in order]
            split = split[order]

        def generator():
            for item in proteins:
                atom_pos = np.asarray(
                    interleave(
                        item["coords"]["N"],
                        item["coords"]["CA"],
                        item["coords"]["C"],
                        item["coords"]["O"],
                    )
                )
                atom_label = np.asarray(["N", "CA", "C", "O"] * len(item["seq"]))
                atom_mask = ~np.any(np.isnan(atom_pos), axis=-1)
                atom_counts = ak.sum(ak.unflatten(atom_mask, 4), axis=-1)
                atom_pos_masked = ak.unflatten(atom_pos[atom_mask], atom_counts)
                atom_label_masked = ak.unflatten(atom_label[atom_mask], atom_counts)
                residue_label = np.asarray(list(item["seq"]))
                data = {
                    "molecule_id": [[item["name"]]],
                    "molecule_cath": [[item["CATH"]]],
                    "residue_label": [[[residue_label]]],
                    "atom_pos": [[[atom_pos_masked]]],
                    "atom_label": [[[atom_label_masked]]],
                }
                yield ak.Record(data)

        def generate_batches():
            shard: list[ak.Record] = []
            for record in generator():
                shard.append(record)
                if len(shard) == BATCH_SIZE:
                    yield Batch(ak.Array(shard))
                    shard = []
            if shard:
                yield Batch(ak.Array(shard))

        batches = IteratorWithLength(generate_batches(), ceil(len(proteins) / BATCH_SIZE))
        return (
            batches,
            Split(
                {"ProteinInvBench_scene_split": split},
                default="ProteinInvBench_scene_split",
            ),
            Assets({}),
        )


def _load_split_lookup(path: Path) -> dict[str, str]:
    split_source = load(path)
    split_lookup: dict[str, str] = {}
    for source_name, target_name in (
        ("train", "train"),
        ("validation", "val"),
        ("test", "test"),
    ):
        for chain_name in split_source[source_name]:
            split_lookup[chain_name] = target_name
    return split_lookup


def build_pipeline():
    config.raw_path = RAW_ROOT
    config.workers = 1
    batches, split, assets = ProteinInvBenchRawAdapter.download()
    transforms = [
        ResolveCathDomain(),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(
            name="swissprot_pdb",
            version="v4",
            api_fallback=True,
            api_workers=4,
        ),
        ReplaceWithStructureFile(),
        CropResiduesToRanges(),
    ]
    for transform in transforms:
        batches, split, assets = _run_transform(transform, batches, split, assets)
    return batches, split, assets


def export_manifest(
    manifest_path: Path | None = None,
) -> dict[str, object]:
    batches, split, assets = build_pipeline()
    manifest_path = manifest_path or (REPO_ROOT / "dataset_manifest.jsonl")
    split_name, split_labels = _split_labels(split)
    rows_written = 0

    with manifest_path.open("w", encoding="utf-8") as handle:
        for batch in batches:
            domain_ids = [str(value) for value in scene_values(batch.data["molecule_id"])]
            uniprots = [str(value) for value in scene_values(batch.data["molecule_uniprot"])]
            sequences = scene_sequences(batch.data["residue_label"])
            range_lists = [
                [[int(start), int(end)] for start, end in parse_ranges(text)]
                for text in scene_values(batch.data["molecule_ranges"])
            ]
            lengths = {len(domain_ids), len(uniprots), len(sequences), len(range_lists)}
            if len(lengths) != 1:
                raise ValueError("Scene columns are misaligned while writing the manifest.")

            for domain_id, uniprot, sequence, ranges in zip(
                domain_ids, uniprots, sequences, range_lists
            ):
                if rows_written >= len(split_labels):
                    raise ValueError("More scenes were materialized than split labels.")
                row = {
                    "domain_id": domain_id,
                    "split": split_labels[rows_written],
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": ranges,
                }
                handle.write(json.dumps(row) + "\n")
                rows_written += 1

    if rows_written != len(split_labels):
        raise ValueError(
            f"Wrote {rows_written} rows but the {split_name} split has {len(split_labels)} labels."
        )

    return {
        "manifest_path": str(manifest_path),
        "rows": rows_written,
        "split_counts": {
            label: int(split_labels.count(label)) for label in sorted(set(split_labels))
        },
        "mapped_local": int(assets.get("mapped_local", 0)),
        "mapped_api": int(assets.get("mapped_api", 0)),
        "skipped": assets.get("skipped", {}),
    }


def _run_transform(transform, batches, split: Split, assets: Assets):
    batch_list = list(batches)
    fit_batches = IteratorWithLength(iter(batch_list), len(batch_list))
    transform.fit(fit_batches, split, assets)
    split = transform.transform_split(split)
    assets = transform.transform_assets(assets)
    output_batches = []
    masks = []
    for batch in batch_list:
        transformed = transform.transform_batch(batch)
        if getattr(transform, "filter", False) == "scenes":
            if hasattr(transform, "_account"):
                transform._account(transformed, assets)
            mask = np.asarray(
                ak.to_numpy(ak.ravel(transformed.data["scene_filter"])),
                dtype=bool,
            )
            masks.append(mask)
            transformed.data.pop("scene_filter", None)
            transformed = transformed.filter_scenes(ak.Array(mask))
        if len(transformed) > 0:
            output_batches.append(transformed)
    if masks and split.data:
        split = split.mask_filter(np.concatenate(masks))
    if isinstance(transform, AttachAlphaFoldStructure):
        output_batches, split = _reorder_local_then_api(output_batches, split)
    return output_batches, split, assets


def _reorder_local_then_api(batches, split: Split):
    split_name, labels = _split_labels(split)
    scenes = list(iter_scenes(batches))
    origins = [
        str(scene_values(scene.data["molecule_structure_origin"])[0]) for scene in scenes
    ]
    order = [i for i, origin in enumerate(origins) if origin == "local"]
    order.extend(i for i, origin in enumerate(origins) if origin != "local")
    ordered_scenes = [scenes[i] for i in order]
    ordered_labels = [labels[i] for i in order]
    return _batch_scenes(ordered_scenes), split_from_labels(split_name, ordered_labels)


def _batch_scenes(scenes: list[Batch]) -> list[Batch]:
    batches = []
    for start in range(0, len(scenes), BATCH_SIZE):
        chunk = scenes[start : start + BATCH_SIZE]
        combined = chunk[0]
        for scene in chunk[1:]:
            combined = combined + scene
        batches.append(combined)
    return batches


def _split_labels(split: Split) -> tuple[str, list[str]]:
    split_name = split.default
    codes = np.asarray(split.data[split_name]).reshape(-1)
    names = split.names[split_name]
    return split_name, [names[int(code)] for code in codes]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the ProteinInvBench-on-AlphaFold manifest with Bioverse."
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=REPO_ROOT / "dataset_manifest.jsonl",
        help="Where to write the JSONL manifest.",
    )
    args = parser.parse_args()
    summary = export_manifest(manifest_path=args.manifest_path)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
