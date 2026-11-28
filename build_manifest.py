#!/usr/bin/env python3
"""Build dataset_manifest.jsonl for D_AFCATH from the local raw/ fixture."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("BIOVERSE_RAWDATA_ROOT", str(ROOT / "raw"))

from bioverse.factory import TransformFactory, _load_config, _load_module  # noqa: E402
from bioverse.transforms.scene_columns import (  # noqa: E402
    parse_ranges,
    scene_sequences,
    scene_values,
    split_labels,
)


def release_manifest_rows(cfg_path: Path) -> list[dict]:
    cfg = _load_config(cfg_path, "datasets")
    if isinstance(cfg["adapter"], dict):
        adapter_name, adapter_kwargs = next(iter(cfg["adapter"].items()))
    else:
        adapter_name, adapter_kwargs = cfg["adapter"], {}
    adapter = _load_module(adapter_name, "adapters")
    transforms = TransformFactory(cfg.get("transforms", []))
    batches, split, _assets = adapter.download(**(adapter_kwargs or {}))
    batches, split, _assets = transforms(batches, split, _assets)

    _key, labels = split_labels(split)
    rows: list[dict] = []
    offset = 0
    for batch in batches:
        names = scene_values(batch.data["molecule_id"])
        uniprots = scene_values(batch.data["molecule_uniprot"])
        range_texts = scene_values(batch.data["molecule_ranges"])
        sequences = scene_sequences(batch.data["residue_label"])
        batch_labels = labels[offset : offset + len(names)]
        offset += len(names)
        for name, split_name, uniprot, range_text, sequence in zip(
            names, batch_labels, uniprots, range_texts, sequences
        ):
            rows.append(
                {
                    "domain_id": name,
                    "split": split_name,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": [
                        [int(start), int(end)]
                        for start, end in parse_ranges(range_text)
                    ],
                }
            )
    return rows


def main() -> None:
    cfg_path = ROOT / "datasets" / "D_AFCATH.yaml"
    if not cfg_path.exists():
        print(f"Missing dataset config: {cfg_path}", file=sys.stderr)
        sys.exit(1)
    rows = release_manifest_rows(cfg_path)
    out = ROOT / "dataset_manifest.jsonl"
    with open(out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()