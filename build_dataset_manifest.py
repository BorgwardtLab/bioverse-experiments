#!/usr/bin/env python3
"""Build a ProteinInvBench-on-AlphaFold manifest with Bioverse transforms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import awkward as ak

REPO_ROOT = Path(__file__).resolve().parent
BIOVERSE_ROOT = REPO_ROOT.parent / "bioverse"
if str(BIOVERSE_ROOT) not in sys.path:
    sys.path.insert(0, str(BIOVERSE_ROOT))

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.transform import Compose
from bioverse.transforms.attach_alpha_fold_structure import AttachAlphaFoldStructure
from bioverse.transforms.crop_residues_to_ranges import CropResiduesToRanges
from bioverse.transforms.project_ranges_through_sifts import ProjectRangesThroughSifts
from bioverse.transforms.replace_with_structure_file import ReplaceWithStructureFile
from bioverse.transforms.resolve_cath_domain import ResolveCathDomain
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import config


def build_pipeline() -> Compose:
    return Compose(
        ResolveCathDomain(),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(name="swissprot_pdb", version="v4", api_fallback=True),
    )


def build_manifest(output_path: Path) -> dict[str, int]:
    config.raw_path = REPO_ROOT / "raw"
    config.workers = 1

    batches, split, assets = ProteinInvBenchAdapter.download()
    pipeline = build_pipeline()
    batches, split, assets = pipeline(batches, split, assets)
    replace = ReplaceWithStructureFile()
    crop = CropResiduesToRanges()

    split_key = split.default
    split_names = split.names[split_key]
    split_codes = list(split.data[split_key])
    empty_crop = 0

    n_written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        split_index = 0
        for batch in batches:
            for batch_index in range(len(batch)):
                scene = batch[batch_index : batch_index + 1]
                scene = replace.transform_batch(scene)
                scene = crop.transform_batch(scene)
                keep = bool(ak.to_numpy(ak.ravel(scene.data["scene_filter"]))[0])
                if not keep:
                    empty_crop += 1
                    split_index += 1
                    continue
                row = {
                    "domain_id": str(scene_values(scene.data["molecule_id"])[0]),
                    "split": split_names[int(split_codes[split_index])],
                    "uniprot": str(scene_values(scene.data["molecule_uniprot"])[0]),
                    "sequence": str(scene_sequences(scene.data["residue_label"])[0]),
                    "ranges": [
                        list(pair)
                        for pair in parse_ranges(
                            scene_values(scene.data["molecule_ranges"])[0]
                        )
                    ],
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                split_index += 1
                n_written += 1

    skipped = assets.get("skipped", {})
    return {
        "written": n_written,
        "mapped_local": int(assets.get("mapped_local", 0)),
        "mapped_api": int(assets.get("mapped_api", 0)),
        "no_domain": len(skipped.get("no_domain", [])),
        "no_uniprot": len(skipped.get("no_uniprot", [])),
        "no_alphafold": len(skipped.get("no_alphafold", [])),
        "empty_crop": empty_crop,
    }


def main() -> None:
    output_path = REPO_ROOT / "dataset_manifest.jsonl"
    stats = build_manifest(output_path)
    print(json.dumps({"output": str(output_path), **stats}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
