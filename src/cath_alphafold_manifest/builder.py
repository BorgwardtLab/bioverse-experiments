"""Assemble dataset_manifest.jsonl rows."""

from __future__ import annotations

import json
from pathlib import Path

from cath_alphafold_manifest.alphafold import load_alphafold_sequence
from cath_alphafold_manifest.cath import load_domain_boundaries, resolve_seqres_ranges
from cath_alphafold_manifest.sifts import load_sifts, project_seqres_ranges

SPLIT_ALIASES = {"train": "train", "validation": "val", "test": "test"}


def load_splits(path: Path) -> dict[str, str]:
    """Return {proteininvbench_chain_name: split}."""
    with path.open() as handle:
        raw = json.load(handle)
    split_for_name: dict[str, str] = {}
    for split_key, names in raw.items():
        split = SPLIT_ALIASES.get(split_key)
        if split is None:
            raise ValueError(f"Unknown split key {split_key!r}")
        for name in names:
            split_for_name[name] = split
    return split_for_name


def crop_sequence(
    residues: dict[int, str],
    uniprot_ranges: list[tuple[int, int]],
) -> str | None:
    parts: list[str] = []
    for start, end in uniprot_ranges:
        for pos in range(start, end + 1):
            aa = residues.get(pos)
            if aa is None:
                return None
            parts.append(aa)
    return "".join(parts)


def build_manifest(
    repo_root: Path | str,
    *,
    output_path: Path | str | None = None,
    allow_fetch: bool = True,
) -> list[dict]:
    repo_root = Path(repo_root)
    raw = repo_root / "raw"
    chain_set = raw / "ProteinInvBench/data/cath4.2/chain_set.jsonl"
    splits_file = raw / "ProteinInvBench/data/cath4.2/chain_set_splits.json"
    sifts_file = raw / "SIFTS/pdb_chain_uniprot.csv"
    cath_file = raw / "CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    af_v4 = raw / "AlphaFoldDB/v4/swissprot_pdb"
    af_api = raw / "AlphaFoldDB/api"

    split_for_name = load_splits(splits_file)
    sifts = load_sifts(sifts_file)
    boundaries = load_domain_boundaries(cath_file)

    rows: list[dict] = []

    with chain_set.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            domain_id = entry["name"]
            split = split_for_name.get(domain_id)
            if split is None:
                continue

            seqres_ranges = resolve_seqres_ranges(boundaries, domain_id)
            if not seqres_ranges:
                continue

            mapping = sifts.get(domain_id)
            if mapping is None:
                continue

            uniprot_ranges = project_seqres_ranges(mapping, seqres_ranges)
            if not uniprot_ranges:
                continue

            residues = load_alphafold_sequence(
                mapping.uniprot,
                swissprot_v4=af_v4,
                api_cache=af_api,
                allow_fetch=allow_fetch,
            )
            if not residues:
                continue

            sequence = crop_sequence(residues, uniprot_ranges)
            if not sequence:
                continue

            rows.append(
                {
                    "domain_id": domain_id,
                    "split": split,
                    "uniprot": mapping.uniprot,
                    "sequence": sequence,
                    "ranges": uniprot_ranges,
                }
            )

    if output_path is not None:
        out = Path(output_path)
        with out.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    return rows