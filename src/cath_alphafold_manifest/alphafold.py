"""Load AlphaFold structure sequences (UniProt residue numbering)."""

from __future__ import annotations

import gzip
import urllib.error
import urllib.request
from pathlib import Path

THREE_TO_ONE = {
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
    "UNK": "X",
}


def sequence_from_pdb(path: Path) -> dict[int, str]:
    """Return {uniprot_residue_number: one_letter_aa} from ATOM records."""
    open_fn = gzip.open if path.suffix == ".gz" else open
    mode = "rt" if path.suffix == ".gz" else "r"
    residues: dict[int, str] = {}
    with open_fn(path, mode) as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            resnum = int(line[22:26].strip())
            aa3 = line[17:20].strip()
            residues[resnum] = THREE_TO_ONE.get(aa3, "X")
    return residues


def local_structure_path(
    uniprot: str,
    *,
    swissprot_v4: Path,
    api_cache: Path,
) -> Path | None:
    v4 = swissprot_v4 / f"AF-{uniprot}-F1-model_v4.pdb.gz"
    if v4.is_file():
        return v4
  # API cache ships v6 models when v4 archives are absent.
    v6 = api_cache / f"AF-{uniprot}-F1-model_v6.pdb"
    if v6.is_file():
        return v6
    return None


def fetch_alphafold_v4(uniprot: str, timeout: float = 60.0) -> dict[int, str] | None:
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v4.pdb"
    request = urllib.request.Request(url, headers={"User-Agent": "cath-alphafold-manifest/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None
    residues: dict[int, str] = {}
    for line in text.splitlines():
        if not line.startswith("ATOM"):
            continue
        resnum = int(line[22:26].strip())
        aa3 = line[17:20].strip()
        residues[resnum] = THREE_TO_ONE.get(aa3, "X")
    return residues if residues else None


def load_alphafold_sequence(
    uniprot: str,
    *,
    swissprot_v4: Path,
    api_cache: Path,
    allow_fetch: bool = True,
) -> dict[int, str] | None:
    local = local_structure_path(uniprot, swissprot_v4=swissprot_v4, api_cache=api_cache)
    if local is not None:
        return sequence_from_pdb(local)
    if allow_fetch:
        return fetch_alphafold_v4(uniprot)
    return None