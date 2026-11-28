from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

ALPHAFOLD_V4_URL = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v4.pdb"
USER_AGENT = "proteininvbench-alphafold/0.1"


def local_structure_paths(raw_root: Path, accession: str) -> list[Path]:
    return [
        raw_root / "AlphaFoldDB" / "v4" / "swissprot_pdb" / f"AF-{accession}-F1-model_v4.pdb.gz",
        raw_root / "AlphaFoldDB" / "v4" / "swissprot_pdb" / f"AF-{accession}-F1-model_v4.pdb",
        raw_root / "AlphaFoldDB" / "api" / f"AF-{accession}-F1-model_v4.pdb",
        raw_root / "AlphaFoldDB" / "api" / f"AF-{accession}-F1-model_v6.pdb",
    ]


def resolve_structure_file(
    raw_root: Path,
    accession: str,
    *,
    fetch: bool,
    cache_dir: Path | None = None,
) -> Path | None:
    for path in local_structure_paths(raw_root, accession):
        if path.is_file():
            return path

    if not fetch:
        return None

    cache_dir = cache_dir or (raw_root / "AlphaFoldDB" / "api")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"AF-{accession}-F1-model_v4.pdb"
    if dest.is_file():
        return dest

    url = ALPHAFOLD_V4_URL.format(accession=accession)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except urllib.error.HTTPError:
        return None
    except urllib.error.URLError:
        return None

    if not data or b"ATOM" not in data[:4096]:
        return None
    dest.write_bytes(data)
    return dest