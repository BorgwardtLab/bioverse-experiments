"""Build dataset_manifest.jsonl for the ProteinInvBench CATH 4.2 subsample."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from .id_mapping import (
    build_alphafold_index,
    build_api_index,
    choose_alphafold_candidate,
    load_cath_domain_boundaries,
    load_sifts_segments,
    resolve_invbench_domain_mapping,
)
from .pdb_io import sequence_for_ranges

SPLIT_LABELS = {"train": "train", "validation": "val", "test": "test"}


def _split_lookup(splits_path: Path) -> dict[str, str]:
    splits = json.loads(splits_path.read_text())
    lookup: dict[str, str] = {}
    for raw_label, names in splits.items():
        label = SPLIT_LABELS.get(raw_label)
        if label is None:
            raise KeyError(f"Unexpected split name {raw_label!r}")
        for name in names:
            lookup[name] = label
    return lookup


def _iter_chains(chain_set_path: Path) -> Iterable[tuple[str, str]]:
    with open(chain_set_path) as handle:
        for line in handle:
            record = json.loads(line)
            name = record["name"]
            seq = record.get("seq") or ""
            yield name, seq


def build_manifest(
    raw_dir: Path,
    output_path: Path | None = None,
    *,
    use_api: bool = True,
) -> list[dict]:
    raw_dir = raw_dir.resolve()
    if output_path is None:
        output_path = raw_dir.parent / "dataset_manifest.jsonl"
    else:
        output_path = output_path.resolve()

    cath_path = (
        raw_dir
        / "CATH"
        / "v4_2_0"
        / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    sifts_path = raw_dir / "SIFTS" / "pdb_chain_uniprot.csv"
    chain_set = raw_dir / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    splits_path = raw_dir / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
    local_af = raw_dir / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    api_dir = raw_dir / "AlphaFoldDB" / "api"

    cath_boundaries = load_cath_domain_boundaries(cath_path)
    sifts_segments = load_sifts_segments(sifts_path)
    split_lookup = _split_lookup(splits_path)
    local_index = build_alphafold_index(local_af, version="v4")
    api_index = build_api_index(api_dir)

    rows: list[dict] = []
    for name, seq in _iter_chains(chain_set):
        split = split_lookup.get(name)
        if split is None:
            continue
        mapped = resolve_invbench_domain_mapping(
            name, sifts_segments, cath_boundaries, seq=seq
        )
        if not mapped:
            continue
        chosen = choose_alphafold_candidate(
            mapped, local_index, api_index, api_dir, use_api=use_api
        )
        if chosen is None:
            continue
        uniprot, ranges, pdb_path = chosen
        sequence = sequence_for_ranges(pdb_path, ranges)
        if sequence is None:
            continue
        rows.append(
            {
                "domain_id": name,
                "split": split,
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": [[start, end] for start, end in ranges],
            }
        )

    with open(output_path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("raw"),
        help="Directory containing the fixed subsample inputs (default: raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: <repo>/dataset_manifest.jsonl)",
    )
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="Do not fetch missing AlphaFold structures from the public API",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = args.raw if args.raw.is_absolute() else repo_root / args.raw
    output = args.output
    if output is not None and not output.is_absolute():
        output = repo_root / output
    rows = build_manifest(raw_dir, output, use_api=not args.no_api)
    out = output or (repo_root / "dataset_manifest.jsonl")
    print(f"Wrote {len(rows)} entries to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())