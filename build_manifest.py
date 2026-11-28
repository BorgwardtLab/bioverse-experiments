#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for the AFCATH dataset.

Recreates the ProteinInvBench CATH 4.2 dataset on AlphaFold structures by
running the Bioverse ``D_AFCATH`` pipeline against the fixed 80-chain
subsample shipped under ``raw/`` in this repository:

    ProteinInvBenchAdapter
      -> ResolveCathDomain          (pick the chain's CATH 4.2 domain)
      -> ProjectRangesThroughSifts  (SEQRES -> UniProt residue numbers)
      -> AttachAlphaFoldStructure   (local AlphaFold file, else API fallback)
      -> ReplaceWithStructureFile   (adopt the AlphaFold structure's residues)
      -> CropResiduesToRanges       (crop to the mapped UniProt ranges)
      -> ShuffleWithinSplit         (reorder scenes inside each partition)

Chains with no CATH domain, no SIFTS/UniProt mapping, or no resolvable
AlphaFold structure are dropped by the pipeline itself; no row is invented
for them. The result is written as one JSON object per line to
``dataset_manifest.jsonl`` at the root of this repository.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RAW_ROOT = REPO_ROOT / "raw"
WORK_ROOT = Path(os.environ.get("BIOVERSE_AFCATH_WORKDIR", "/tmp/bioverse_afcath_build"))

# Point Bioverse's raw/dataset roots at this repository's fixed input subsample
# and a scratch work directory, before importing anything that reads them.
os.environ["BIOVERSE_RAWDATA_ROOT"] = str(RAW_ROOT)
os.environ.setdefault("BIOVERSE_ROOT", str(WORK_ROOT))
os.environ.setdefault("BIOVERSE_DATASET_ROOT", str(WORK_ROOT / "datasets"))

if WORK_ROOT.exists():
    shutil.rmtree(WORK_ROOT)
WORK_ROOT.mkdir(parents=True, exist_ok=True)

import awkward as ak  # noqa: E402

from bioverse.utilities import config  # noqa: E402

config.workers = 1  # tiny dataset; keep everything in-process and deterministic

from bioverse.factory import DatasetFactory  # noqa: E402
from bioverse.transforms.scene_columns import scene_sequences, scene_values  # noqa: E402


def contiguous_ranges(numbers: list[int]) -> list[list[int]]:
    """Group residue numbers into inclusive [start, end] contiguous segments."""
    ranges: list[list[int]] = []
    start = prev = None
    for number in sorted(set(numbers)):
        if start is None:
            start = prev = number
            continue
        if number == prev + 1:
            prev = number
        else:
            ranges.append([start, prev])
            start = prev = number
    if start is not None:
        ranges.append([start, prev])
    return ranges


def main() -> None:
    dataset = DatasetFactory("D_AFCATH")

    # ShuffleWithinSplit drops the intermediate molecule_ranges/molecule_domain_id
    # columns from the released scene, so the UniProt ranges actually covered by
    # the cropped structure are recovered from the kept residue_number column
    # itself rather than from that upstream text column.
    rows = []
    for shard in dataset.shards:
        names = scene_values(shard.data["molecule_id"])
        uniprots = scene_values(shard.data["molecule_uniprot"])
        sequences = scene_sequences(shard.data["residue_label"])
        for index in range(len(shard)):
            residue_numbers = [
                int(value)
                for value in ak.to_list(ak.ravel(shard.data["residue_number"][index]))
                if value is not None
            ]
            ranges = contiguous_ranges(residue_numbers)
            rows.append(
                {
                    "domain_id": str(names[index]),
                    "uniprot": str(uniprots[index]),
                    "sequence": sequences[index],
                    "ranges": ranges,
                }
            )

    split = dataset.split
    key = split.default
    codes = split.data[key]
    partition_names = split.names[key]
    labels = [partition_names[int(code)] for code in codes]
    if len(labels) != len(rows):
        raise RuntimeError(
            f"Split has {len(labels)} entries but the dataset has {len(rows)} rows."
        )
    for row, label in zip(rows, labels):
        row["split"] = label

    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with open(out_path, "w") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {
                        "domain_id": row["domain_id"],
                        "split": row["split"],
                        "uniprot": row["uniprot"],
                        "sequence": row["sequence"],
                        "ranges": row["ranges"],
                    }
                )
                + "\n"
            )

    print(f"Wrote {len(rows)} rows to {out_path}")
    skipped = dataset.assets.get("skipped", {})
    for reason, names in skipped.items():
        print(f"  dropped ({reason}): {len(names)} -> {names}")


if __name__ == "__main__":
    main()
