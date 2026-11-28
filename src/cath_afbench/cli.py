"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from .build import build_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build dataset_manifest.jsonl from raw ProteinInvBench inputs."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("raw"),
        help="Path to the raw data directory (default: ./raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset_manifest.jsonl"),
        help="Output manifest path (default: dataset_manifest.jsonl)",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Do not download AlphaFold structures missing from local and api caches",
    )
    args = parser.parse_args(argv)
    raw_dir = args.raw.resolve()
    output_path = args.output.resolve()

    stats = build_manifest(raw_dir, output_path, fetch_api=not args.no_fetch)
    print(
        f"Wrote {stats['written']} / {stats['total']} chains to {output_path}",
        flush=True,
    )
    for key, value in sorted(stats.items()):
        if key not in {"total", "written"} and value:
            print(f"  {key}: {value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())