from __future__ import annotations

import argparse
import json
from pathlib import Path

from cath_alphafold_manifest.alphafold import crop_sequence
from cath_alphafold_manifest.cath import (
    load_cath_seqres_domains,
    parse_pdb_chain_name,
)
from cath_alphafold_manifest.paths import (
    cath_boundaries_path,
    chain_set_path,
    repo_root,
    sifts_path,
    splits_path,
)
from cath_alphafold_manifest.ranges import uniprot_positions_to_ranges
from cath_alphafold_manifest.sifts import load_sifts, project_seqres_segments


def load_splits(path: Path) -> dict[str, str]:
    with path.open() as handle:
        raw = json.load(handle)
    mapping: dict[str, str] = {}
    for domain_id in raw.get("train", []):
        mapping[domain_id] = "train"
    for domain_id in raw.get("validation", []):
        mapping[domain_id] = "val"
    for domain_id in raw.get("test", []):
        mapping[domain_id] = "test"
    return mapping


def build_manifest(root: Path | None = None) -> list[dict]:
    base = repo_root(root)
    cath_domains = load_cath_seqres_domains(cath_boundaries_path(base))
    sifts = load_sifts(sifts_path(base))
    splits = load_splits(splits_path(base))

    records: list[dict] = []
    with chain_set_path(base).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            name = entry["name"]
            split = splits.get(name)
            if split is None:
                continue

            pdb_id, chain_id = parse_pdb_chain_name(name)
            seqres_domain = cath_domains.get((pdb_id, chain_id))
            if seqres_domain is None:
                continue

            sifts_key = (pdb_id, chain_id)
            sifts_segments = sifts.get(sifts_key)
            if not sifts_segments:
                continue

            projected = project_seqres_segments(seqres_domain, sifts_segments)
            if projected is None:
                continue
            uniprot, uniprot_positions = projected

            sequence = crop_sequence(base, uniprot, uniprot_positions)
            if sequence is None:
                continue

            record = {
                "domain_id": name,
                "split": split,
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": uniprot_positions_to_ranges(uniprot_positions),
            }
            records.append(record)

    return records


def write_manifest(records: list[dict], output: Path) -> None:
    with output.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build ProteinInvBench CATH 4.2 manifest on AlphaFold structures."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root (defaults to current working directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (defaults to <root>/dataset_manifest.jsonl).",
    )
    args = parser.parse_args(argv)
    base = repo_root(args.root)
    output = args.output or (base / "dataset_manifest.jsonl")
    records = build_manifest(base)
    write_manifest(records, output)


if __name__ == "__main__":
    main()