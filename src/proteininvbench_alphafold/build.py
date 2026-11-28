"""Build dataset_manifest.jsonl from raw inputs."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from proteininvbench_alphafold.alphafold import (
    crop_sequence,
    fetch_alphafold_pdb,
    load_residue_map,
    resolve_structure_path,
)
from proteininvbench_alphafold.cath import cath_segments_for_chain, load_cath_domains
from proteininvbench_alphafold.sifts import load_sifts, seqres_to_uniprot


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _split_map(splits_path: Path) -> dict[str, str]:
    data = json.loads(splits_path.read_text())
    out: dict[str, str] = {}
    for name in data.get("train", []):
        out[name] = "train"
    for name in data.get("validation", []):
        out[name] = "val"
    for name in data.get("test", []):
        out[name] = "test"
    return out


def _load_chain_set(path: Path) -> dict[str, dict]:
    chains: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        chains[row["name"]] = row
    return chains


def _clip_seqres_segments(
    segments: list[tuple[int, int]], res_beg: int, res_end: int
) -> list[tuple[int, int]]:
    """Intersect CATH SEQRES segments with the SIFTS-mapped residue span."""
    clipped: list[tuple[int, int]] = []
    for start, end in segments:
        lo = max(start, res_beg)
        hi = min(end, res_end)
        if lo <= hi:
            clipped.append((lo, hi))
    return clipped


def _project_segments(
    segments: list[tuple[int, int]], sifts_row,
) -> list[tuple[int, int]] | None:
    """Project SEQRES segments to inclusive UniProt ranges."""
    clipped = _clip_seqres_segments(
        segments, sifts_row.res_beg, sifts_row.res_end
    )
    if not clipped:
        return None
    ranges: list[tuple[int, int]] = []
    for start, end in clipped:
        u_start = seqres_to_uniprot(start, sifts_row)
        u_end = seqres_to_uniprot(end, sifts_row)
        if u_start is None or u_end is None:
            return None
        ranges.append((u_start, u_end))
    return ranges


def build_manifest(
    raw_root: Path | None = None,
    output: Path | None = None,
    fetch_missing: bool = True,
) -> list[dict]:
    """Build manifest rows for every chain in the subsample chain set."""
    root = raw_root or (_repo_root() / "raw")
    out_path = output or (_repo_root() / "dataset_manifest.jsonl")

    chains = _load_chain_set(
        root / "ProteinInvBench/data/cath4.2/chain_set.jsonl"
    )
    splits = _split_map(
        root / "ProteinInvBench/data/cath4.2/chain_set_splits.json"
    )
    sifts = load_sifts(root / "SIFTS/pdb_chain_uniprot.csv")
    cath = load_cath_domains(
        root / "CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    api_cache = root / "AlphaFoldDB/api"

    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for domain_id in sorted(chains):
            split = splits.get(domain_id)
            if split is None:
                continue

            sifts_row = sifts.get(domain_id)
            if sifts_row is None:
                continue

            domains = cath.get(domain_id)
            seqres_segments = cath_segments_for_chain(domains)
            if not seqres_segments:
                continue

            uniprot_ranges = _project_segments(seqres_segments, sifts_row)
            if not uniprot_ranges:
                continue

            struct_path = resolve_structure_path(
                sifts_row.uniprot, root, api_cache
            )
            if struct_path is None and fetch_missing:
                fetched = tmp_path / f"AF-{sifts_row.uniprot}-F1-model_v4.pdb"
                if fetch_alphafold_pdb(sifts_row.uniprot, fetched):
                    struct_path = fetched
            if struct_path is None:
                continue

            residue_map = load_residue_map(struct_path)
            sequence = crop_sequence(residue_map, uniprot_ranges)
            if not sequence:
                continue

            rows.append(
                {
                    "domain_id": domain_id,
                    "split": split,
                    "uniprot": sifts_row.uniprot,
                    "sequence": sequence,
                    "ranges": uniprot_ranges,
                }
            )

    with out_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return rows


def main() -> None:
    rows = build_manifest()
    print(f"Wrote {len(rows)} entries to dataset_manifest.jsonl")


if __name__ == "__main__":
    main()