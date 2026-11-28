"""Load AlphaFold structures (local v4, cache, or API)."""

from __future__ import annotations

import gzip
import urllib.error
import urllib.request
from pathlib import Path

from proteininvbench_alphafold.sequence import AA3_TO_1


def _read_pdb_lines(path: Path) -> list[str]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt") as handle:
            return handle.read().splitlines()
    return path.read_text().splitlines()


def resolve_structure_path(
    uniprot: str,
    raw_root: Path,
    api_cache: Path,
) -> Path | None:
    """Return local AlphaFold v4 path if present."""
    v4 = raw_root / "AlphaFoldDB/v4/swissprot_pdb" / f"AF-{uniprot}-F1-model_v4.pdb.gz"
    if v4.is_file():
        return v4
    cached = api_cache / f"AF-{uniprot}-F1-model_v6.pdb"
    if cached.is_file():
        return cached
    return None


def fetch_alphafold_pdb(uniprot: str, dest: Path) -> bool:
    """Fetch AlphaFold v4 structure from EBI API into dest."""
    url = (
        f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v4.pdb"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            dest.write_bytes(response.read())
        return True
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return False


def load_residue_map(path: Path) -> dict[int, str]:
    """Map UniProt residue number -> one-letter sequence from ATOM records."""
    seq: dict[int, str] = {}
    for line in _read_pdb_lines(path):
        if not line.startswith("ATOM  "):
            continue
        resname = line[17:20].strip()
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        if line[12:16].strip() != "CA":
            continue
        if resname not in AA3_TO_1:
            continue
        seq[resseq] = AA3_TO_1[resname]
    return seq


def crop_sequence(
    residue_map: dict[int, str], ranges: list[tuple[int, int]]
) -> str | None:
    """Concatenate sequence across inclusive UniProt ranges."""
    letters: list[str] = []
    for start, end in ranges:
        for pos in range(start, end + 1):
            aa = residue_map.get(pos)
            if aa is None:
                return None
            letters.append(aa)
    return "".join(letters)