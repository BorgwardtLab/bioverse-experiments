"""Build dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .id_mapping import (
    build_alphafold_index,
    cath_domains_for_chain,
    choose_alphafold_candidate,
    load_cath_domain_boundaries,
    load_sifts_segments,
    load_splits,
    parse_invbench_name,
    pick_cath_domain,
    uniprot_ranges_for_segments,
)
from .pdb import load_residue_one_letter, sequence_for_ranges


def default_raw_root(repo_root: Path) -> Path:
    return repo_root / "raw"


def build_manifest(
    raw_root: Path,
    output_path: Path,
    *,
    use_api: bool = True,
) -> dict[str, int]:
    invbench = raw_root / "ProteinInvBench" / "data" / "cath4.2"
    chain_set_path = invbench / "chain_set.jsonl"
    splits_path = invbench / "chain_set_splits.json"
    sifts_path = raw_root / "SIFTS" / "pdb_chain_uniprot.csv"
    cath_path = (
        raw_root
        / "CATH"
        / "v4_2_0"
        / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    local_af = raw_root / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    api_cache = raw_root / "AlphaFoldDB" / "api"

    sifts = load_sifts_segments(sifts_path)
    cath_boundaries = load_cath_domain_boundaries(cath_path)
    splits = load_splits(splits_path)
    local_index = build_alphafold_index(local_af, version="v4")

    records: list[dict] = []
    stats = {
        "total": 0,
        "written": 0,
        "skipped_no_domain": 0,
        "skipped_no_uniprot": 0,
        "skipped_no_alphafold": 0,
        "skipped_empty_crop": 0,
    }

    with open(chain_set_path) as handle:
        for line in handle:
            entry = json.loads(line)
            name = entry["name"]
            sequence_hint = entry.get("seq") or ""
            stats["total"] += 1

            if name not in splits:
                continue

            pdb_id, chain = parse_invbench_name(name)
            domain_ids = cath_domains_for_chain(pdb_id, chain, cath_boundaries)
            domain_id = pick_cath_domain(domain_ids, cath_boundaries, sequence_hint)
            if domain_id is None:
                stats["skipped_no_domain"] += 1
                continue

            seqres_ranges = cath_boundaries[domain_id]
            mapped = uniprot_ranges_for_segments(
                seqres_ranges, sifts.get((pdb_id, chain), [])
            )
            if not mapped:
                stats["skipped_no_uniprot"] += 1
                continue

            chosen = choose_alphafold_candidate(
                mapped, local_index, api_cache, use_api=use_api
            )
            if chosen is None:
                stats["skipped_no_alphafold"] += 1
                continue

            uniprot, up_ranges, structure_path = chosen
            residues = load_residue_one_letter(structure_path)
            cropped = sequence_for_ranges(residues, up_ranges)
            if cropped is None:
                stats["skipped_empty_crop"] += 1
                continue

            records.append(
                {
                    "domain_id": name,
                    "split": splits[name],
                    "uniprot": uniprot,
                    "sequence": cropped,
                    "ranges": [[lo, hi] for lo, hi in up_ranges],
                }
            )
            stats["written"] += 1

    with open(output_path, "w") as out:
        for record in records:
            out.write(json.dumps(record, separators=(",", ":")) + "\n")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ProteinInvBench CATH 4.2 AlphaFold dataset_manifest.jsonl"
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Path to raw data directory (default: <repo>/raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output manifest path (default: dataset_manifest.jsonl in repo root)",
    )
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="Do not fetch missing AlphaFold structures from the API",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    raw_root = args.raw or default_raw_root(repo_root)
    output_path = args.output or (repo_root / "dataset_manifest.jsonl")

    stats = build_manifest(raw_root, output_path, use_api=not args.no_api)
    print(json.dumps({"output": str(output_path), **stats}, indent=2))


if __name__ == "__main__":
    main()