"""Build ``dataset_manifest.jsonl`` for the AlphaFold ProteinInvBench CATH 4.2 dataset.

This script runs the Bioverse ``D_AFCATH`` dataset — the ``ProteinInvBenchAdapter``
followed by the CATH / SIFTS / AlphaFold transform chain defined in
``bioverse/datasets/D_AFCATH.yaml`` — against the fixed 80-chain subsample shipped
under ``raw/`` in this repository, and writes one manifest row per resolved chain.

Usage::

    python build_manifest.py

The Bioverse package must be importable (``pip install -e <path-to-bioverse>``).
Raw data paths default to the ``raw/`` directory next to this script; set
``BIOVERSE_RAWDATA_ROOT`` to override. A scratch directory is used to materialize
the intermediate dataset build; set ``BIOVERSE_ROOT`` to override its location.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RAW_ROOT = REPO_ROOT / "raw"

# Bioverse resolves raw-data and build paths from these environment variables at
# import time, so they must be set before ``bioverse`` is imported.
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(RAW_ROOT))
os.environ.setdefault(
    "BIOVERSE_ROOT", str(Path(tempfile.gettempdir()) / "bioverse_afcath_build")
)

import awkward as ak  # noqa: E402
import numpy as np  # noqa: E402
from bioverse.factory import DatasetFactory  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"


def _split_labels(dataset) -> list[str]:
    """Per-scene partition names ("train" / "val" / "test") in shard order."""
    key = dataset.split.default
    codes = np.asarray(dataset.split.data[key]).reshape(-1)
    names = dataset.split.names[key]
    return [names[int(code)] for code in codes]


def _contiguous_ranges(residue_numbers: np.ndarray) -> list[list[int]]:
    """Collapse ascending residue numbers into inclusive contiguous segments."""
    ranges = []
    start = prev = int(residue_numbers[0])
    for value in residue_numbers[1:]:
        value = int(value)
        if value == prev + 1:
            prev = value
            continue
        ranges.append([start, prev])
        start = prev = value
    ranges.append([start, prev])
    return ranges


def build_manifest() -> list[dict]:
    dataset = DatasetFactory("D_AFCATH")
    labels = _split_labels(dataset)

    rows = []
    offset = 0
    for shard in dataset.shards:
        for index in range(len(shard)):
            domain_id = str(ak.flatten(shard.data["molecule_id"][index], axis=None)[0])
            uniprot = str(
                ak.flatten(shard.data["molecule_uniprot"][index], axis=None)[0]
            )
            sequence = "".join(
                str(residue)
                for residue in ak.flatten(shard.data["residue_label"][index], axis=None)
            )
            residue_numbers = np.asarray(
                ak.flatten(shard.data["residue_number"][index], axis=None), dtype=int
            )
            rows.append(
                {
                    "domain_id": domain_id,
                    "split": labels[offset + index],
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": _contiguous_ranges(residue_numbers),
                }
            )
        offset += len(shard)
    return rows


def main() -> None:
    rows = build_manifest()
    with open(MANIFEST_PATH, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
