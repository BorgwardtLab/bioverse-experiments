from __future__ import annotations

import argparse
import json
from pathlib import Path

from proteininvbench_alphafold.alphafold import resolve_structure_file
from proteininvbench_alphafold.data import (
    iter_chain_set,
    load_cath_seqres_domains,
    load_sifts,
    load_splits,
    seqres_to_uniprot_ranges,
)
from proteininvbench_alphafold.pdb import crop_sequence, uniprot_sequence_from_pdb


def build_manifest(
    repo_root: Path,
    *,
    fetch_alphafold: bool = True,
    manifest_name: str = "dataset_manifest.jsonl",
) -> list[dict]:
    raw = repo_root / "raw"
    chain_set = raw / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
    splits_path = raw / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
    sifts_path = raw / "SIFTS" / "pdb_chain_uniprot.csv"
    cath_path = raw / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"

    split_by_chain = load_splits(splits_path)
    sifts = load_sifts(sifts_path)
    cath_domains = load_cath_seqres_domains(cath_path)

    records: list[dict] = []
    for entry in iter_chain_set(chain_set):
        domain_id = entry["name"]
        if domain_id not in split_by_chain:
            continue

        if domain_id not in sifts:
            continue

        if domain_id not in cath_domains:
            continue

        mapping = sifts[domain_id]
        uniprot_ranges = seqres_to_uniprot_ranges(cath_domains[domain_id], mapping)
        if not uniprot_ranges:
            continue

        structure_path = resolve_structure_file(
            raw,
            mapping.uniprot,
            fetch=fetch_alphafold,
        )
        if structure_path is None:
            continue

        residues = uniprot_sequence_from_pdb(structure_path)
        if not residues:
            continue

        sequence, ranges = crop_sequence(residues, uniprot_ranges)
        if not sequence or not ranges:
            continue

        records.append(
            {
                "domain_id": domain_id,
                "split": split_by_chain[domain_id],
                "uniprot": mapping.uniprot,
                "sequence": sequence,
                "ranges": ranges,
            }
        )

    manifest_path = repo_root / manifest_name
    with open(manifest_path, "w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Write dataset_manifest.jsonl for ProteinInvBench CATH 4.2 on AlphaFold.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Task repository root (contains raw/ and receives dataset_manifest.jsonl).",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Do not download AlphaFold structures when no local file exists.",
    )
    args = parser.parse_args(argv)
    build_manifest(args.repo_root, fetch_alphafold=not args.no_fetch)


if __name__ == "__main__":
    main()