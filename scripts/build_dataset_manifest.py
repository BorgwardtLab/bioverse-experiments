"""Build ``dataset_manifest.jsonl`` for the AlphaFold-cropped ProteinInvBench
CATH 4.2 dataset.

This recreates the ProteinInvBench CATH 4.2 inverse-folding dataset on
AlphaFold structures. For every PDB chain in ProteinInvBench's chain set:

1. the chain's CATH 4.2 domain is resolved and its SEQRES boundaries are
   looked up (``ResolveCathDomain``);
2. those SEQRES boundaries are projected through SIFTS onto UniProt residue
   numbers, which are the residue numbers AlphaFold structures use
   (``ProjectRangesThroughSifts``);
3. the AlphaFold Swiss-Prot v4 structure for that UniProt accession is
   located -- a local file under ``raw/`` if present, otherwise fetched from
   the AlphaFold API (``AttachAlphaFoldStructure``);
4. that structure is parsed (``ReplaceWithStructureFile``) and cropped to the
   projected UniProt ranges (``CropResiduesToRanges``).

A chain is dropped at whichever step first fails to resolve a domain, a
UniProt accession, or an AlphaFold structure. This is a Bioverse dataset
(``bioverse/datasets/D_AFCATH.yaml`` in the sibling ``bioverse`` checkout):
a ``ProteinInvBenchAdapter`` followed by that five-transform chain. This
script releases it from the fixed 100-chain subsample under ``raw/`` and
writes one manifest row per surviving chain.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Must be set before importing bioverse.utilities.config, which reads these
# once at import time.
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(REPO_ROOT / "raw"))
os.environ.setdefault(
    "BIOVERSE_DATASET_ROOT", str(REPO_ROOT / ".bioverse_cache" / "datasets")
)

MANIFEST_PATH = REPO_ROOT / "dataset_manifest.jsonl"


def _parse_ranges(text: str) -> list[list[int]]:
    """Parse a ``"12-45,50-60"`` range string into ``[[12, 45], [50, 60]]``."""
    text = (text or "").strip()
    if not text:
        return []
    pairs = []
    for part in text.split(","):
        start, _, end = part.partition("-")
        pairs.append([int(start), int(end)])
    return pairs


def main() -> None:
    from bioverse.utilities import config

    config.workers = int(os.environ.get("BIOVERSE_WORKERS", "1"))

    from bioverse.factory import DatasetFactory
    from bioverse.transforms.scene_columns import scene_sequences, scene_values

    dataset = DatasetFactory("D_AFCATH")

    split = dataset.split
    split_key = split.default
    split_labels = split.names[split_key]
    split_codes = split.data[split_key]

    rows = []
    scene_index = 0
    for batch in dataset.shards:
        domain_ids = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        range_texts = scene_values(batch.data["molecule_ranges"])
        sequences = scene_sequences(batch.data["residue_label"])
        for domain_id, uniprot, range_text, sequence in zip(
            domain_ids, uniprots, range_texts, sequences
        ):
            rows.append(
                {
                    "domain_id": str(domain_id),
                    "split": split_labels[int(split_codes[scene_index])],
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": _parse_ranges(range_text),
                }
            )
            scene_index += 1

    with MANIFEST_PATH.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    skipped = dataset.assets.get("skipped", {})
    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")
    for reason, names in skipped.items():
        print(f"  dropped {len(names)} chains: {reason}")


if __name__ == "__main__":
    main()
