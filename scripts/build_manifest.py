#!/usr/bin/env python3
"""Build ``dataset_manifest.jsonl`` for the CATH 4.2-on-AlphaFold dataset.

This recreates the ProteinInvBench CATH 4.2 dataset on AlphaFold structures,
as a Bioverse dataset: an adapter (``ProteinInvBenchAdapter``) followed by a
chain of transforms (``ResolveCathDomain``, ``ProjectRangesThroughSifts``,
``AttachAlphaFoldStructure``, ``ReplaceWithStructureFile``,
``CropResiduesToRanges``), wired together as the ``D_AFCATH`` dataset config
in the ``bioverse`` package (see ``bioverse/bioverse/datasets/D_AFCATH.yaml``).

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

from bioverse.factory import DatasetFactory  # noqa: E402
from bioverse.transforms.scene_columns import (  # noqa: E402
    parse_ranges,
    scene_sequences,
    scene_values,
)


def build_manifest_rows() -> list[dict]:
    """Release ``D_AFCATH`` and collect one manifest row per surviving chain."""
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
        range_texts = scene_values(shard.data["molecule_ranges"])
        sequences = scene_sequences(shard.data["residue_label"])
        for i in range(len(shard)):
            partition = partition_names[int(partition_codes[scene_index])]
            rows.append(
                {
                    "domain_id": str(domain_ids[i]),
                    "split": partition,
                    "uniprot": str(uniprots[i]),
                    "sequence": sequences[i],
                    "ranges": [list(pair) for pair in parse_ranges(range_texts[i])],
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
