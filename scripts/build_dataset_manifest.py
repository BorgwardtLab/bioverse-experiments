#!/usr/bin/env python3
"""Build ``dataset_manifest.jsonl`` for the AFCATH dataset.

Recreates the ProteinInvBench CATH 4.2 dataset on AlphaFold structures using
the Bioverse ``D_AFCATH`` dataset: the ``ProteinInvBenchAdapter`` followed by
the ``ResolveCathDomain -> ProjectRangesThroughSifts -> AttachAlphaFoldStructure
-> ReplaceWithStructureFile -> CropResiduesToRanges`` transform chain (see
``bioverse/datasets/D_AFCATH.yaml`` in the ``bioverse`` repository).

All raw inputs are read from the ``raw/`` directory at the root of this
repository (set as ``BIOVERSE_RAWDATA_ROOT``) - the fixed 80-chain
ProteinInvBench CATH 4.2 subsample described in ``raw/subsample.json``. No
archive downloads are triggered; only chains whose AlphaFold structure is
missing both locally and from the pre-fetched API cache fall back to a live
AlphaFold API request.

Usage
-----

.. code-block:: bash

   python scripts/build_dataset_manifest.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "raw"
MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"

# Must be set before importing bioverse.utilities.config, which reads
# BIOVERSE_RAWDATA_ROOT at import time.
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(RAW_ROOT))

import awkward as ak  # noqa: E402

from bioverse.factory import DatasetFactory  # noqa: E402
from bioverse.utilities import config  # noqa: E402


def contiguous_ranges(residue_numbers: list[int]) -> list[list[int]]:
    """Collapse sorted, unique residue numbers into inclusive [start, end] pairs."""
    if not residue_numbers:
        return []
    ranges: list[list[int]] = [[residue_numbers[0], residue_numbers[0]]]
    for number in residue_numbers[1:]:
        if number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ranges


def build_manifest() -> list[dict]:
    config.workers = 1
    dataset = DatasetFactory("D_AFCATH")

    split_key = dataset.split.default
    split_names = dataset.split.names[split_key]
    split_codes = dataset.split.data[split_key]

    rows = []
    scene_index = 0
    for shard in dataset.shards:
        domain_ids = ak.to_list(shard.data["molecule_id"])
        uniprots = ak.to_list(shard.data["molecule_uniprot"])
        residue_labels = ak.to_list(shard.data["residue_label"])
        residue_numbers = ak.to_list(shard.data["residue_number"])

        for domain_id, uniprot, labels, numbers in zip(
            domain_ids, uniprots, residue_labels, residue_numbers
        ):
            domain_id = domain_id[0][0]
            uniprot = uniprot[0][0]
            sequence = "".join(labels[0][0][0])
            numbers = [int(n) for n in numbers[0][0][0]]
            split = split_names[int(split_codes[scene_index])]
            scene_index += 1

            rows.append(
                {
                    "domain_id": domain_id,
                    "split": split,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": contiguous_ranges(numbers),
                }
            )

    if scene_index != len(split_codes):
        raise RuntimeError(
            f"Processed {scene_index} scenes but split has {len(split_codes)} entries."
        )
    return rows


def main() -> None:
    rows = build_manifest()
    with open(MANIFEST_PATH, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")
    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
