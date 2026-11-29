#!/usr/bin/env python3
"""Build ``dataset_manifest.jsonl`` for the CATH 4.2-on-AlphaFold dataset.

This recreates the ProteinInvBench CATH 4.2 dataset on AlphaFold structures,
as a Bioverse dataset: an adapter (``ProteinInvBenchAdapter``) followed by a
chain of transforms (``ResolveCathDomain``, ``ProjectRangesThroughSifts``,
``AttachAlphaFoldStructure``, ``ReplaceWithStructureFile``,
``CropResiduesToRanges``, ``ShuffleWithinSplit``), wired together as the
``D_AFCATH`` dataset config in the ``bioverse`` package (see
``bioverse/bioverse/datasets/D_AFCATH.yaml``).

For every ProteinInvBench chain under ``raw/``:

  1. ``ResolveCathDomain`` resolves the chain's CATH 4.2 domain and its
     SEQRES residue ranges.
  2. ``ProjectRangesThroughSifts`` projects those SEQRES ranges through SIFTS
     onto UniProt residue numbers (AlphaFold numbering).
  3. ``AttachAlphaFoldStructure`` picks the AlphaFold Swiss-Prot v4 structure
     for that UniProt accession, preferring the file under
     ``raw/AlphaFoldDB/v4/swissprot_pdb`` and otherwise an AlphaFold API
     fetch cached under ``raw/AlphaFoldDB/api``.
  4. ``ReplaceWithStructureFile`` parses that AlphaFold structure.
  5. ``CropResiduesToRanges`` crops it to the UniProt ranges from step 2.

Chains that cannot be resolved at any step (no CATH domain, no SIFTS/UniProt
mapping, or no AlphaFold structure) are dropped by the chain itself.

Requires the ``bioverse`` package (editable install of the sibling
``bioverse`` clone, e.g. ``pip install -e ../bioverse``).

Usage
-----
    python scripts/build_manifest.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "raw"
MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"

# raw/ is the fixed, complete input: point Bioverse's raw-data root at it so
# every lookup (ProteinInvBench release, SIFTS, CATH boundaries, AlphaFold
# Swiss-Prot structures, AlphaFold API cache) resolves to files already
# present there instead of downloading archives.
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(RAW_PATH))
# Keep the released, sharded dataset out of the task repository; it is a
# rebuildable cache, not an input or the deliverable.
os.environ.setdefault("BIOVERSE_ROOT", str(Path.home() / ".cache" / "bioverse_afcath"))

from bioverse.utilities import config  # noqa: E402

# A single worker avoids spawning a multiprocessing pool for this small
# (100-chain) release and keeps execution deterministic and easy to debug.
config.workers = 1

import awkward as ak  # noqa: E402

from bioverse.factory import DatasetFactory  # noqa: E402
from bioverse.transforms.scene_columns import scene_sequences, scene_values  # noqa: E402


def _flatten_ints(node: object) -> list[int]:
    """Flatten a nested (scene-stripped) field into a flat list of ints."""
    values: list[int] = []

    def walk(value: object) -> None:
        if isinstance(value, list):
            for child in value:
                walk(child)
        elif value is not None:
            values.append(int(value))

    walk(node)
    return values


def scene_residue_numbers(array: ak.Array) -> list[list[int]]:
    """One flat, ordered list of residue numbers per scene."""
    return [_flatten_ints(scene) for scene in ak.to_list(array)]


def contiguous_ranges(residue_numbers: list[int]) -> list[list[int]]:
    """Inclusive [start, end] pairs for each run of consecutive integers."""
    if not residue_numbers:
        return []
    ordered = sorted(residue_numbers)
    ranges = []
    start = prev = ordered[0]
    for number in ordered[1:]:
        if number == prev + 1:
            prev = number
            continue
        ranges.append([start, prev])
        start = prev = number
    ranges.append([start, prev])
    return ranges


def build_manifest_rows() -> list[dict]:
    """Release ``D_AFCATH`` and collect one manifest row per surviving chain.

    ``D_AFCATH`` ends with ``ShuffleWithinSplit``, which drops the
    intermediate ``molecule_ranges`` bookkeeping column once cropping is
    done. The cropped structure's own ``residue_number`` field (UniProt
    numbers) is the source of truth for the ranges a chain actually kept, so
    ``ranges`` is recomputed from it directly rather than from that dropped
    column.
    """
    dataset = DatasetFactory("D_AFCATH")
    split = dataset.split
    split_key = split.default
    partition_names = split.names[split_key]
    partition_codes = split.data[split_key]

    rows = []
    scene_index = 0
    for shard in dataset.shards:
        domain_ids = scene_values(shard.data["molecule_id"])
        uniprots = scene_values(shard.data["molecule_uniprot"])
        sequences = scene_sequences(shard.data["residue_label"])
        residue_numbers = scene_residue_numbers(shard.data["residue_number"])
        for i in range(len(shard)):
            partition = partition_names[int(partition_codes[scene_index])]
            ranges = contiguous_ranges(residue_numbers[i])
            assert sum(end - start + 1 for start, end in ranges) == len(sequences[i])
            rows.append(
                {
                    "domain_id": str(domain_ids[i]),
                    "split": partition,
                    "uniprot": str(uniprots[i]),
                    "sequence": sequences[i],
                    "ranges": ranges,
                }
            )
            scene_index += 1
    return rows


def main() -> None:
    rows = build_manifest_rows()
    with open(MANIFEST_PATH, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
