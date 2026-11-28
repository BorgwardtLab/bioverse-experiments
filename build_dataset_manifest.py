#!/usr/bin/env python3
"""Build the ProteinInvBench CATH-on-AlphaFold manifest with Bioverse."""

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
from bioverse.transforms.scene_columns import scene_sequences, scene_values, split_labels
from bioverse.utilities import config


def contiguous_ranges(numbers: list[int]) -> list[list[int]]:
    """Convert sorted residue numbers into inclusive contiguous ranges."""
    if not numbers:
        return []
    ranges = [[int(numbers[0]), int(numbers[0])]]
    for number in numbers[1:]:
        number = int(number)
        if number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        elif number > ranges[-1][1]:
            ranges.append([number, number])
    return ranges


def flatten_numbers(node) -> list[int]:
    if isinstance(node, list):
        numbers = []
        for child in node:
            numbers.extend(flatten_numbers(child))
        return numbers
    return [int(node)]


def manifest_rows():
    config.raw_path = REPO_ROOT / "raw"
    config.workers = 1

    batches, split, assets = ProteinInvBenchAdapter.download(sort=False)
    pipeline = Compose(
        ResolveCathDomain(),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(api_fallback=True, api_workers=1),
        ReplaceWithStructureFile(),
        CropResiduesToRanges(),
    )
    batches, split, assets = pipeline(batches, split, assets)
    del assets

    labels = split_labels(split)[1]
    label_index = 0
    for batch in batches:
        ids = [str(value) for value in scene_values(batch.data["molecule_id"])]
        uniprots = [str(value) for value in scene_values(batch.data["molecule_uniprot"])]
        sequences = scene_sequences(batch.data["residue_label"])
        residue_numbers = [
            flatten_numbers(scene) for scene in ak.to_list(batch.data["residue_number"])
        ]
        for domain_id, uniprot, sequence, numbers in zip(
            ids, uniprots, sequences, residue_numbers
        ):
            yield {
                "domain_id": domain_id,
                "split": labels[label_index],
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": contiguous_ranges(numbers),
            }
            label_index += 1

    if label_index != len(labels):
        raise ValueError(f"Wrote {label_index} rows for {len(labels)} split labels")


def main() -> None:
    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows():
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
