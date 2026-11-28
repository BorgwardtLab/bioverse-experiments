from __future__ import annotations

import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

from cath_alphafold_manifest.constants import ALPHAFOLD_API_URL, THREE_TO_ONE
from cath_alphafold_manifest.paths import api_cache_alphafold_pdb, local_alphafold_pdb


def _parse_pdb_sequence(path: Path) -> dict[int, str]:
    """One-letter sequence indexed by residue number (UniProt for AlphaFold)."""
    residues: OrderedDict[int, str] = OrderedDict()
    with path.open() as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            resseq = int(line[22:26].strip())
            resname = line[17:20].strip()
            letter = THREE_TO_ONE.get(resname)
            if letter is None:
                return {}
            residues[resseq] = letter
    return dict(residues)


def resolve_alphafold_pdb_path(root: Path, uniprot: str) -> Path | None:
    local = local_alphafold_pdb(root, uniprot)
    if local.is_file():
        return local
    cached = api_cache_alphafold_pdb(root, uniprot)
    if cached.is_file():
        return cached
    return None


def fetch_alphafold_pdb(root: Path, uniprot: str) -> Path | None:
    existing = resolve_alphafold_pdb_path(root, uniprot)
    if existing is not None:
        return existing

    url = ALPHAFOLD_API_URL.format(uniprot=uniprot)
    request = urllib.request.Request(
        url, headers={"User-Agent": "cath-alphafold-manifest/0.1"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None

    cache_dir = root / "raw" / "AlphaFoldDB" / "api"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = api_cache_alphafold_pdb(root, uniprot)
    dest.write_bytes(data)
    return dest


def crop_sequence(
    root: Path, uniprot: str, uniprot_positions: list[int]
) -> str | None:
    pdb_path = fetch_alphafold_pdb(root, uniprot)
    if pdb_path is None:
        return None
    full = _parse_pdb_sequence(pdb_path)
    if not full:
        return None
    letters: list[str] = []
    for pos in uniprot_positions:
        letter = full.get(pos)
        if letter is None:
            return None
        letters.append(letter)
    return "".join(letters)