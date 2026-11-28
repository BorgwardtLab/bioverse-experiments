"""Command line entry point: build ``dataset_manifest.jsonl``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cath_af_manifest.build import build_manifest

#: Repository root: three levels up from this file (src/cath_af_manifest/cli.py).
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cath-af-manifest",
        description=(
            "Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold "
            "structures and write it as dataset_manifest.jsonl."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=_REPO_ROOT / "raw",
        help="Path to the task's raw/ input directory (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_REPO_ROOT / "dataset_manifest.jsonl",
        help="Output manifest path (default: %(default)s).",
    )
    parser.add_argument(
        "--fetch-cache-dir",
        type=Path,
        default=_REPO_ROOT / ".af_fetch_cache",
        help=(
            "Directory to cache AlphaFold structures fetched live from the "
            "API in (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Never fetch missing AlphaFold structures from the live API.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Log every dropped chain and its reason.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    result = build_manifest(
        raw_dir=args.raw_dir,
        fetch_cache_dir=args.fetch_cache_dir,
        allow_fetch=not args.no_fetch,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for row in result.rows:
            fh.write(json.dumps(row.to_json_dict()))
            fh.write("\n")

    print(
        f"Wrote {len(result.rows)} rows to {args.out} "
        f"({len(result.dropped)} of {result.total_chains} chains dropped).",
        file=sys.stderr,
    )
    if result.dropped:
        by_reason: dict[str, int] = {}
        for reason in result.dropped.values():
            key = reason.split(":", 1)[0]
            by_reason[key] = by_reason.get(key, 0) + 1
        for reason, count in sorted(by_reason.items()):
            print(f"  {count:3d}  {reason}", file=sys.stderr)
        if args.verbose:
            for name, reason in sorted(result.dropped.items()):
                print(f"  dropped {name}: {reason}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
