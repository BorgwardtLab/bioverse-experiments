"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from cath_alphafold_manifest.builder import build_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Root of the task repository (contains raw/ and receives dataset_manifest.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: <repo-root>/dataset_manifest.jsonl).",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Do not download structures missing from raw/AlphaFoldDB.",
    )
    args = parser.parse_args()
    output = args.output or (args.repo_root / "dataset_manifest.jsonl")
    rows = build_manifest(args.repo_root, output_path=output, allow_fetch=not args.no_fetch)
    print(f"Wrote {len(rows)} entries to {output}")


if __name__ == "__main__":
    main()