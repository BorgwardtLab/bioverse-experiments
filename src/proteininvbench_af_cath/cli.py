"""Command-line entrypoint for building the dataset manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from .builder import build_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recreate the ProteinInvBench CATH 4.2 subset on AlphaFold structures."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing raw/ and where dataset_manifest.jsonl will be written.",
    )
    args = parser.parse_args()
    stats = build_manifest(args.root.resolve())
    print(
        "wrote {written} rows to {path} (dropped {dropped} of {total})".format(
            written=stats["written"],
            path=stats["output_path"],
            dropped=stats["dropped"],
            total=stats["total"],
        )
    )
    for reason, count in sorted(stats["drop_reasons"].items()):
        print(f"drop_reason[{reason}]={count}")
