"""Command line entry point for building ``dataset_manifest.jsonl``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .alphafold_source import AlphaFoldSource
from .manifest import build_manifest

logger = logging.getLogger(__name__)


def _default_repo_root() -> Path:
    # src/cath_af_manifest/cli.py -> src/cath_af_manifest -> src -> <repo root>
    return Path(__file__).resolve().parents[2]


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = _default_repo_root()
    raw_root = repo_root / "raw"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=raw_root,
        help="Root of the fixed input subsample directory (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "dataset_manifest.jsonl",
        help="Path to write the manifest to (default: %(default)s)",
    )
    parser.add_argument(
        "--fetch-cache-dir",
        type=Path,
        default=None,
        help=(
            "Directory to cache AlphaFold structures fetched from the API in "
            "(default: <output's directory>/.alphafold_fetch_cache)"
        ),
    )
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Never fall back to the AlphaFold API; drop chains that need it",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout, in seconds, for AlphaFold API calls (default: %(default)s)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    raw_root: Path = args.raw_root
    chain_set_path = raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    splits_path = raw_root / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
    sifts_path = raw_root / "SIFTS" / "pdb_chain_uniprot.csv"
    cath_boundaries_path = (
        raw_root / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    v4_dir = raw_root / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    api_cache_dir = raw_root / "AlphaFoldDB" / "api"
    fetch_cache_dir = args.fetch_cache_dir or (args.output.parent / ".alphafold_fetch_cache")

    alphafold_source = AlphaFoldSource(
        v4_dir=v4_dir,
        api_cache_dir=api_cache_dir,
        fetch_cache_dir=fetch_cache_dir,
        allow_network=not args.no_network,
        timeout=args.timeout,
    )

    rows, stats = build_manifest(
        chain_set_path=chain_set_path,
        splits_path=splits_path,
        sifts_path=sifts_path,
        cath_boundaries_path=cath_boundaries_path,
        alphafold_source=alphafold_source,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_json_dict(), separators=(",", ":")))
            handle.write("\n")

    logger.info("Wrote %d rows to %s", len(rows), args.output)
    logger.info("Build stats: %s", json.dumps(stats.as_dict()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
