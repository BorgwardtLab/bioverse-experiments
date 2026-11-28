from __future__ import annotations

import argparse
import json
from pathlib import Path

from .builder import write_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recreate ProteinInvBench CATH 4.2 entries on AlphaFold structures."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing the raw/ directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Manifest output path. Defaults to <repo-root>/dataset_manifest.jsonl.",
    )
    parser.add_argument(
        "--no-live-fetch",
        action="store_true",
        help="Use only locally available AlphaFold files and the raw/AlphaFoldDB/api cache.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_path, rows, skipped = write_manifest(
        repo_root=args.repo_root.resolve(),
        output_path=args.output.resolve() if args.output is not None else None,
        allow_live_fetch=not args.no_live_fetch,
    )
    summary = {
        "output": str(output_path),
        "rows": len(rows),
        "skipped": {key: len(value) for key, value in skipped.items()},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
