#!/usr/bin/env python3
import csv
import gzip
import json
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
CHAIN_SET_PATH = RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set.jsonl"
SPLITS_PATH = RAW / "ProteinInvBench" / "data" / "cath4.2" / "chain_set_splits.json"
SIFTS_PATH = RAW / "SIFTS" / "pdb_chain_uniprot.csv"
CATH_PATH = RAW / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
AF_V4_DIR = RAW / "AlphaFoldDB" / "v4" / "swissprot_pdb"
AF_API_DIR = RAW / "AlphaFoldDB" / "api"
AF_FETCH_DIR = Path(tempfile.gettempdir()) / "bioverse-experiments-af-cache"
OUTPUT_PATH = ROOT / "dataset_manifest.jsonl"

AA3_TO_AA1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
    "XLE": "J",
    "UNK": "X",
}


def load_chain_names(path: Path) -> list[str]:
    names: list[str] = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            names.append(json.loads(line)["name"])
    return names


def load_splits(path: Path) -> dict[str, str]:
    split_data = json.loads(path.read_text())
    split_map: dict[str, str] = {}
    for split_name, names in split_data.items():
        manifest_split = "val" if split_name == "validation" else split_name
        for name in names:
            split_map[name] = manifest_split
    return split_map


def load_sifts(path: Path, valid_names: set[str]) -> dict[str, list[dict[str, int | str]]]:
    rows_by_chain: dict[str, list[dict[str, int | str]]] = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            if line.startswith("PDB,CHAIN,"):
                fieldnames = line.rstrip("\n").split(",")
                break
        else:
            raise ValueError(f"Could not find SIFTS header in {path}")

        reader = csv.DictReader(handle, fieldnames=fieldnames)
        for row in reader:
            chain_name = f"{row['PDB']}.{row['CHAIN']}"
            if chain_name not in valid_names:
                continue
            rows_by_chain[chain_name].append(
                {
                    "uniprot": row["SP_PRIMARY"],
                    "res_beg": int(row["RES_BEG"]),
                    "res_end": int(row["RES_END"]),
                    "sp_beg": int(row["SP_BEG"]),
                    "sp_end": int(row["SP_END"]),
                }
            )
    return rows_by_chain


def parse_range_text(text: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for segment in text.split(","):
        start_text, end_text = segment.split("-")
        ranges.append((int(start_text), int(end_text)))
    return ranges


def load_cath_ranges(path: Path, valid_names: set[str]) -> dict[str, list[tuple[int, int]]]:
    ranges_by_chain: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            domain_id, range_text = line.rstrip("\n").split("\t")
            chain_name = f"{domain_id[:4]}.{domain_id[4]}"
            if chain_name not in valid_names:
                continue
            ranges_by_chain[chain_name].extend(parse_range_text(range_text))
    return ranges_by_chain


def merge_ranges(ranges: list[tuple[int, int]]) -> list[list[int]]:
    if not ranges:
        return []
    merged: list[list[int]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def project_cath_to_uniprot(
    cath_ranges: list[tuple[int, int]],
    sifts_rows: list[dict[str, int | str]],
) -> tuple[str | None, list[list[int]]]:
    uniprot_ids = {str(row["uniprot"]) for row in sifts_rows}
    if len(uniprot_ids) != 1:
        return None, []

    projected: list[tuple[int, int]] = []
    for cath_start, cath_end in merge_ranges(cath_ranges):
        for row in sifts_rows:
            overlap_start = max(cath_start, int(row["res_beg"]))
            overlap_end = min(cath_end, int(row["res_end"]))
            if overlap_start > overlap_end:
                continue
            offset = int(row["sp_beg"]) - int(row["res_beg"])
            projected.append((overlap_start + offset, overlap_end + offset))

    return next(iter(uniprot_ids)), merge_ranges(projected)


def alphafold_paths(uniprot: str) -> tuple[Path, Path]:
    return (
        AF_V4_DIR / f"AF-{uniprot}-F1-model_v4.pdb.gz",
        AF_API_DIR / f"AF-{uniprot}-F1-model_v6.pdb",
    )


def fetch_alphafold_structure(uniprot: str, destination: Path) -> Path | None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    prediction_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
    try:
        with urllib.request.urlopen(prediction_url) as response:
            prediction_records = json.load(response)
    except urllib.error.URLError:
        return None

    if not prediction_records:
        return None

    pdb_url = prediction_records[0].get("pdbUrl")
    if not pdb_url:
        return None

    try:
        with urllib.request.urlopen(pdb_url) as response, destination.open("wb") as handle:
            handle.write(response.read())
    except urllib.error.URLError:
        if destination.exists():
            destination.unlink()
        return None
    return destination


def ensure_alphafold_structure(uniprot: str) -> tuple[Path | None, str | None]:
    v4_path, api_path = alphafold_paths(uniprot)
    if v4_path.exists():
        return v4_path, "v4"
    if api_path.exists():
        return api_path, "api"
    fetched_path = fetch_alphafold_structure(
        uniprot, AF_FETCH_DIR / f"AF-{uniprot}-F1-model_api.pdb"
    )
    if fetched_path is None:
        return None, None
    return fetched_path, "api_fetch"


def read_pdb_lines(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            yield from handle
        return
    with path.open() as handle:
        yield from handle


def load_alphafold_sequence_by_residue(path: Path) -> dict[int, str]:
    residues: dict[int, str] = {}
    seen_keys: set[tuple[str, int, str]] = set()
    for line in read_pdb_lines(path):
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        alt_loc = line[16].strip()
        if alt_loc and alt_loc != "A":
            continue
        residue_name = line[17:20].strip()
        chain_id = line[21].strip() or "A"
        insertion_code = line[26].strip()
        residue_number = int(line[22:26].strip())
        residue_key = (chain_id, residue_number, insertion_code)
        if residue_key in seen_keys:
            continue
        seen_keys.add(residue_key)
        residues[residue_number] = AA3_TO_AA1.get(residue_name, "X")
    return residues


def crop_sequence(
    residues_by_number: dict[int, str],
    ranges: list[list[int]],
) -> str:
    sequence_parts: list[str] = []
    for start, end in ranges:
        for residue_number in range(start, end + 1):
            residue = residues_by_number.get(residue_number)
            if residue is not None:
                sequence_parts.append(residue)
    return "".join(sequence_parts)


def build_manifest() -> tuple[list[dict[str, object]], Counter]:
    chain_names = load_chain_names(CHAIN_SET_PATH)
    valid_names = set(chain_names)
    split_map = load_splits(SPLITS_PATH)
    sifts_rows = load_sifts(SIFTS_PATH, valid_names)
    cath_ranges = load_cath_ranges(CATH_PATH, valid_names)

    manifest_rows: list[dict[str, object]] = []
    stats: Counter = Counter()

    for domain_id in chain_names:
        split = split_map.get(domain_id)
        if split is None:
            stats["drop_missing_split"] += 1
            continue

        ranges = cath_ranges.get(domain_id)
        if not ranges:
            stats["drop_missing_cath"] += 1
            continue

        sifts_for_chain = sifts_rows.get(domain_id)
        if not sifts_for_chain:
            stats["drop_missing_sifts"] += 1
            continue

        uniprot, projected_ranges = project_cath_to_uniprot(ranges, sifts_for_chain)
        if uniprot is None or not projected_ranges:
            stats["drop_unresolved_uniprot"] += 1
            continue

        structure_path, structure_source = ensure_alphafold_structure(uniprot)
        if structure_path is None:
            stats["drop_unresolved_alphafold"] += 1
            continue

        residues_by_number = load_alphafold_sequence_by_residue(structure_path)
        sequence = crop_sequence(residues_by_number, projected_ranges)
        if not sequence:
            stats["drop_unresolved_alphafold"] += 1
            continue

        manifest_rows.append(
            {
                "domain_id": domain_id,
                "split": split,
                "uniprot": uniprot,
                "sequence": sequence,
                "ranges": projected_ranges,
            }
        )
        stats["kept"] += 1
        stats[f"source_{structure_source}"] += 1

    return manifest_rows, stats


def write_manifest(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> int:
    manifest_rows, stats = build_manifest()
    write_manifest(manifest_rows, OUTPUT_PATH)
    print(f"Wrote {len(manifest_rows)} rows to {OUTPUT_PATH}")
    for key in sorted(stats):
        print(f"{key}: {stats[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
