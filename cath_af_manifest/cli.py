"""Command-line entry point for building ``dataset_manifest.jsonl``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from .pipeline import build_manifest, write_manifest

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold "
            "structures and write dataset_manifest.jsonl."
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_REPO_ROOT / "raw",
        help="Path to the raw/ directory (default: <repo root>/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPO_ROOT / "dataset_manifest.jsonl",
        help="Output manifest path (default: <repo root>/dataset_manifest.jsonl).",
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help=(
            "Never fetch missing AlphaFold structures from the API; only use "
            "what is already present under raw/AlphaFoldDB/."
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    rows, dropped = build_manifest(args.raw_root, allow_network=not args.no_network)
    write_manifest(rows, args.output)

    split_counts = Counter(row.split for row in rows)
    drop_counts = Counter(d.reason for d in dropped)

    logging.info(
        "Wrote %d rows to %s (train=%d, val=%d, test=%d)",
        len(rows),
        args.output,
        split_counts.get("train", 0),
        split_counts.get("val", 0),
        split_counts.get("test", 0),
    )
    if dropped:
        logging.info(
            "Dropped %d chains: %s",
            len(dropped),
            dict(drop_counts),
        )
        for d in dropped:
            logging.debug("  dropped %s (%s): %s", d.domain_id, d.reason, d.detail)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
