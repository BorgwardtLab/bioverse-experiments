from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .builder import build_manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build dataset_manifest.jsonl for the ProteinInvBench CATH subset."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing raw/ and where dataset_manifest.jsonl will be written.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path; defaults to <repo-root>/dataset_manifest.jsonl.",
    )
    args = parser.parse_args()

    rows, skipped = build_manifest(repo_root=args.repo_root.resolve(), output_path=args.output)

    print(
        json.dumps(
            {
                "written_rows": len(rows),
                "skipped_rows": len(skipped),
                "skip_reasons": dict(Counter(item["reason"] for item in skipped)),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
