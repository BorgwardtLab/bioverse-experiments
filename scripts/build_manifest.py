"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

Pipeline (adapter -> chain of transforms), following the bioverse "Adapter ->
Dataset" pattern described in the bioverse documentation:

    ProteinInvBenchAdapter
        -> ResolveCathDomain            resolve the CATH 4.2 domain for each
                                         PDB chain and its SEQRES ranges
        -> ProjectRangesThroughSifts    project SEQRES ranges through SIFTS
                                         onto UniProt residue numbers
        -> AttachAlphaFoldStructure     pick the AlphaFold Swiss-Prot v4
                                         structure for the UniProt accession
                                         (local raw/ file, else the API)
        -> ReplaceWithStructureFile     parse that structure file
        -> CropResiduesToRanges         crop to the inclusive UniProt ranges

Each step in the chain drops chains it cannot resolve. The result is written
as ``dataset_manifest.jsonl`` at the repository root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(REPO_ROOT / "raw"))

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.transform import Compose
from bioverse.transforms import (
    AttachAlphaFoldStructure,
    CropResiduesToRanges,
    ProjectRangesThroughSifts,
    ReplaceWithStructureFile,
    ResolveCathDomain,
)
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import config


def main() -> None:
    print(f"Using raw data from: {config.raw_path}")

    batches, split, assets = ProteinInvBenchAdapter.download()

    pipeline = Compose(
        ResolveCathDomain(pick="closest_sequence_length"),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(name="swissprot_pdb", version="v4", api_fallback=True),
        ReplaceWithStructureFile(),
        CropResiduesToRanges(),
    )

    batches, split, assets = pipeline(batches, split, assets)

    split_key = split.default
    split_names = split.names[split_key]

    manifest_rows = []
    total_scenes = 0
    for batch in batches:
        if len(batch) == 0:
            continue
        names = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        range_text = scene_values(batch.data["molecule_ranges"])
        sequences = scene_sequences(batch.data["residue_label"])
        codes = split.data[split_key][total_scenes : total_scenes + len(names)]
        labels = [split_names[int(code)] for code in codes]
        total_scenes += len(names)

        for name, split_label, uniprot, text, sequence in zip(
            names, labels, uniprots, range_text, sequences
        ):
            ranges = parse_ranges(text)
            manifest_rows.append(
                {
                    "domain_id": str(name),
                    "split": str(split_label),
                    "uniprot": str(uniprot),
                    "sequence": sequence,
                    "ranges": [[int(start), int(end)] for start, end in ranges],
                }
            )

    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with open(out_path, "w") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row) + "\n")

    print(f"Wrote {len(manifest_rows)} rows to {out_path}")

    skipped = assets.get("skipped", {})
    for reason, names in skipped.items():
        print(f"  dropped ({reason}): {len(names)} -> {sorted(names)}")
    print(f"  mapped_local: {assets.get('mapped_local', 0)}")
    print(f"  mapped_api: {assets.get('mapped_api', 0)}")

    from collections import Counter

    split_counts = Counter(row["split"] for row in manifest_rows)
    print(f"  split counts: {dict(split_counts)}")


if __name__ == "__main__":
    main()
