#!/usr/bin/env python3
"""Build ``dataset_manifest.jsonl`` for the AlphaFold-cropped recreation of
the ProteinInvBench CATH 4.2 dataset.

This recreates ProteinInvBench CATH 4.2 chains on AlphaFold Swiss-Prot v4
structures by releasing the bioverse dataset ``D_AFC42U``, which chains:

- ``ProteinInvBenchAdapter``: reads the ProteinInvBench chain set and split
  under ``raw/ProteinInvBench`` (keeping its split, with "validation"
  written as "val").
- ``ResolveCathDomain``: resolves the CATH 4.2 domain for each PDB chain
  from ``raw/CATH``.
- ``ProjectRangesThroughSifts``: projects the domain's SEQRES boundaries
  through SIFTS (``raw/SIFTS``) onto UniProt residue numbers.
- ``AttachAlphaFoldStructure``: picks the local AlphaFold Swiss-Prot v4
  structure for that UniProt accession under
  ``raw/AlphaFoldDB/v4/swissprot_pdb`` when present, otherwise fetches it
  from the AlphaFold API (cached under ``raw/AlphaFoldDB/api``).
- ``ReplaceWithStructureFile`` + ``CropResiduesToRanges``: load that
  AlphaFold structure and crop it to the projected UniProt ranges.

Chains with no resolvable CATH domain, UniProt accession, or AlphaFold
structure are dropped at the corresponding step.

Usage::

    python build_manifest.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RAW_ROOT = REPO_ROOT / "raw"
MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"
DATASET_NAME = "D_AFC42U"

# bioverse reads these from the environment at import time, so they must be
# set before any ``bioverse`` module is imported.
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(RAW_ROOT))
os.environ.setdefault("BIOVERSE_ROOT", str(REPO_ROOT / ".bioverse"))

from bioverse.factory import DatasetFactory  # noqa: E402
from bioverse.transforms.scene_columns import (  # noqa: E402
    parse_ranges,
    scene_sequences,
    scene_values,
    split_labels,
)
from bioverse.utilities import config  # noqa: E402


def build(workers: int | None = None) -> int:
    if workers is not None:
        config.workers = workers

    dataset = DatasetFactory(DATASET_NAME)
    _, labels = split_labels(dataset.split)

    count = 0
    with open(MANIFEST_PATH, "w") as handle:
        for shard in dataset.shards:
            names = scene_values(shard.data["molecule_id"])
            uniprots = scene_values(shard.data["molecule_uniprot"])
            sequences = scene_sequences(shard.data["residue_label"])
            ranges_text = scene_values(shard.data["molecule_ranges"])
            for name, uniprot, sequence, range_text in zip(
                names, uniprots, sequences, ranges_text
            ):
                record = {
                    "domain_id": str(name),
                    "split": labels[count],
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": [[start, end] for start, end in parse_ranges(range_text)],
                }
                handle.write(json.dumps(record) + "\n")
                count += 1

    skipped = dataset.assets.get("skipped", {})
    for reason, dropped in skipped.items():
        print(f"Dropped {len(dropped)} chain(s) ({reason}): {sorted(dropped)}")
    print(f"Wrote {count} record(s) to {MANIFEST_PATH}")
    return count


if __name__ == "__main__":
    # The raw chain set is a fixed 100-chain subsample, so a single worker
    # is plenty and keeps the run deterministic and easy to debug.
    build(workers=1)
