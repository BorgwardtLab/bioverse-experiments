"""Build dataset_manifest.jsonl for the CATH 4.2 ProteinInvBench subsample."""

from __future__ import annotations

import json
from pathlib import Path

from .id_mapping import (
    build_alphafold_index,
    cath_domains_for_chain,
    crop_sequence,
    load_cath_domain_boundaries,
    load_sifts_segments,
    parse_invbench_name,
    resolve_alphafold_structure,
    resolve_invbench_domain_mapping,
    residue_sequences,
)

SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}


def _split_lookup(splits_path: Path) -> dict[str, str]:
    splits = json.loads(splits_path.read_text())
    lookup: dict[str, str] = {}
    for raw_split, names in splits.items():
        mapped = SPLIT_MAP.get(raw_split)
        if mapped is None:
            continue
        for name in names:
            lookup[name] = mapped
    return lookup


def build_manifest(
    raw_dir: Path,
    output_path: Path,
    *,
    fetch_api: bool = True,
) -> dict[str, int]:
    invbench = raw_dir / "ProteinInvBench" / "data" / "cath4.2"
    splits = _split_lookup(invbench / "chain_set_splits.json")
    sifts = load_sifts_segments(raw_dir / "SIFTS" / "pdb_chain_uniprot.csv")
    cath = load_cath_domain_boundaries(
        raw_dir
        / "CATH"
        / "v4_2_0"
        / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    local_index = build_alphafold_index(
        raw_dir / "AlphaFoldDB" / "v4" / "swissprot_pdb", version="v4"
    )
    api_cache = raw_dir / "AlphaFoldDB" / "api"
    api_index = build_alphafold_index(api_cache, version="v6")

    stats = {
        "total": 0,
        "written": 0,
        "skipped_no_domain": 0,
        "skipped_no_uniprot": 0,
        "skipped_no_alphafold": 0,
        "skipped_no_crop": 0,
        "skipped_no_split": 0,
    }
    rows: list[dict] = []
    sequence_cache: dict[Path, dict[int, str]] = {}

    with open(invbench / "chain_set.jsonl") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            stats["total"] += 1
            name = entry["name"]
            split = splits.get(name)
            if split is None:
                stats["skipped_no_split"] += 1
                continue

            pdb_id, chain = parse_invbench_name(name)
            if not cath_domains_for_chain(pdb_id, chain, cath):
                stats["skipped_no_domain"] += 1
                continue

            mapped = resolve_invbench_domain_mapping(
                name, sifts, cath, seq=entry.get("seq")
            )
            if not mapped:
                stats["skipped_no_uniprot"] += 1
                continue

            chosen = None
            structure_path = None
            for uniprot, ranges in mapped:
                path = resolve_alphafold_structure(
                    uniprot,
                    local_index,
                    api_cache,
                    api_index=api_index,
                    use_api=fetch_api,
                )
                if path is not None:
                    chosen = (uniprot, ranges)
                    structure_path = path
                    break
            if chosen is None or structure_path is None:
                stats["skipped_no_alphafold"] += 1
                continue

            uniprot, ranges = chosen
            if structure_path not in sequence_cache:
                sequence_cache[structure_path] = residue_sequences(structure_path)
            sequence = crop_sequence(sequence_cache[structure_path], ranges)
            if sequence is None:
                stats["skipped_no_crop"] += 1
                continue

            rows.append(
                {
                    "domain_id": name,
                    "split": split,
                    "uniprot": uniprot,
                    "sequence": sequence,
                    "ranges": [[start, end] for start, end in ranges],
                }
            )
            stats["written"] += 1

    with open(output_path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    return stats