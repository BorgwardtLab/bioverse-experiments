from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .builder import build_manifest, write_manifest


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build dataset_manifest.jsonl for the ProteinInvBench CATH 4.2 AlphaFold recreation."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root containing raw/ and the output manifest.",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    repo_root = args.repo_root.resolve()

    result = build_manifest(repo_root)
    manifest_path = write_manifest(repo_root, result)

    split_counts = Counter(row.split for row in result.rows)
    print(f"wrote {len(result.rows)} rows to {manifest_path}")
    print(f"split counts: {dict(sorted(split_counts.items()))}")
    print(f"source counts: {dict(sorted(result.source_counts.items()))}")
    print(f"dropped {len(result.dropped)} rows")
    if result.dropped:
        drop_reasons = Counter(result.dropped.values())
        print(f"drop reasons: {dict(sorted(drop_reasons.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
