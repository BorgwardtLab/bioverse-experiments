#!/usr/bin/env python3
"""Materialize ProteinInvBench CATH 4.2 on AlphaFold via Bioverse and write dataset_manifest.jsonl."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import awkward as ak

REPO_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(REPO_ROOT / "raw"))
os.environ.setdefault("BIOVERSE_DATASET_ROOT", str(REPO_ROOT / ".bioverse" / "datasets"))

from bioverse.factory import TransformFactory, _load_config, _load_module
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values


def run_pipeline():
    cfg = _load_config(REPO_ROOT / "D_AFCATH.yaml", None)
    cfg["name"] = "D_AFCATH"

    adapter_cfg = cfg["adapter"]
    if isinstance(adapter_cfg, dict):
        name, kwargs = next(iter(adapter_cfg.items()))
    else:
        name, kwargs = str(adapter_cfg), {}
    adapter = _load_module(name, "adapters")
    transforms = TransformFactory(cfg.get("transforms", []))

    batches, split, assets = adapter.download(**(kwargs or {}))
    batches, split, assets = transforms(batches, split, assets)
    return list(batches), split, assets


def export_manifest(batches, split) -> list[dict]:
    key = split.default
    codes = ak.to_numpy(split.data[key]).reshape(-1)
    labels = [split.names[key][int(code)] for code in codes]

    scene_index = 0
    records: list[dict] = []
    for batch in batches:
        names = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        range_texts = scene_values(batch.data["molecule_ranges"])
        sequences = scene_sequences(batch.data["residue_label"])
        for name, uniprot, range_text, sequence in zip(
            names, uniprots, range_texts, sequences
        ):
            if scene_index >= len(labels):
                raise RuntimeError("More scenes than split labels after filtering")
            record = {
                "domain_id": str(name),
                "split": labels[scene_index],
                "uniprot": str(uniprot),
                "sequence": sequence,
                "ranges": parse_ranges(range_text),
            }
            records.append(record)
            scene_index += 1
    if scene_index != len(labels):
        raise RuntimeError(
            f"Split has {len(labels)} labels but batches produced {scene_index} scenes"
        )
    return records


def main() -> int:
    batches, split, assets = run_pipeline()
    records = export_manifest(batches, split)
    out_path = REPO_ROOT / "dataset_manifest.jsonl"
    with out_path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    skipped = assets.get("skipped", {})
    print(
        f"Wrote {len(records)} entries to {out_path.name} "
        f"(skipped: { {k: len(v) for k, v in skipped.items()} })",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())