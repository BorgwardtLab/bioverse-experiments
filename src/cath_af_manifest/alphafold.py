"""Resolve the AlphaFold Swiss-Prot v4 structure file for a UniProt accession.

Resolution order:

1. The locally shipped Swiss-Prot v4 archive copy
   (``raw/AlphaFoldDB/v4/swissprot_pdb/AF-<acc>-F1-model_v4.pdb.gz``).
2. A locally cached copy from a previous API fetch
   (``raw/AlphaFoldDB/api/AF-<acc>-F1-model_v<N>.pdb`` or our own fetch
   cache directory).
3. A live fetch from the AlphaFold API, accepted only when the API's own
   "official" (Google DeepMind, ``providerId == "GDM"``) entry for this
   accession is returned -- i.e. a genuine AlphaFold database entry for
   this UniProt accession, as opposed to an unrelated community model that
   happens to share a UniProt accession but was never part of the
   Swiss-Prot archive.

When none of these resolve, the caller should treat the structure as
unresolvable and drop the row, per the task's explicit rule.
"""

from __future__ import annotations

import glob
import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

API_PREDICTION_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
_OFFICIAL_PROVIDER_ID = "GDM"
_REQUEST_TIMEOUT_SECONDS = 20


@dataclass(frozen=True)
class ResolvedStructure:
    accession: str
    path: Path
    source: str  # "local_archive" | "local_api_cache" | "fetched"


def _find_local_archive_copy(accession: str, alphafold_root: Path) -> Path | None:
    candidate = (
        alphafold_root / "v4" / "swissprot_pdb" / f"AF-{accession}-F1-model_v4.pdb.gz"
    )
    return candidate if candidate.exists() else None


def _find_local_api_cache_copy(accession: str, *roots: Path) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        matches = sorted(glob.glob(str(root / f"AF-{accession}-F1-model_v*.pdb")))
        if matches:
            return Path(matches[0])
    return None


def _fetch_official_entry_metadata(accession: str) -> dict | None:
    """Query the AlphaFold API and return the official entry's metadata, if any."""
    url = API_PREDICTION_URL.format(accession=accession)
    try:
        with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
        logger.info("AlphaFold API fetch failed for %s: %s", accession, exc)
        return None

    if not isinstance(payload, list):
        return None
    expected_model_entity_id = f"AF-{accession}-F1"
    for entry in payload:
        if (
            entry.get("providerId") == _OFFICIAL_PROVIDER_ID
            and entry.get("modelEntityId") == expected_model_entity_id
        ):
            return entry
    return None


def _fetch_and_cache(accession: str, cache_dir: Path) -> Path | None:
    entry = _fetch_official_entry_metadata(accession)
    if entry is None:
        return None
    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    version = entry.get("latestVersion", "fetched")
    destination = cache_dir / f"AF-{accession}-F1-model_v{version}.pdb"
    try:
        with urllib.request.urlopen(pdb_url, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
            data = response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        logger.info("AlphaFold structure download failed for %s: %s", accession, exc)
        return None

    destination.write_bytes(data)
    return destination


def resolve_structure(
    accession: str,
    alphafold_root: Path,
    fetch_cache_dir: Path,
    allow_fetch: bool = True,
) -> ResolvedStructure | None:
    """Resolve the AlphaFold structure file for ``accession``, if possible."""
    local_archive = _find_local_archive_copy(accession, alphafold_root)
    if local_archive is not None:
        return ResolvedStructure(accession, local_archive, "local_archive")

    local_api_cache = _find_local_api_cache_copy(
        accession, alphafold_root / "api", fetch_cache_dir
    )
    if local_api_cache is not None:
        return ResolvedStructure(accession, local_api_cache, "local_api_cache")

    if not allow_fetch:
        return None

    fetched = _fetch_and_cache(accession, fetch_cache_dir)
    if fetched is not None:
        return ResolvedStructure(accession, fetched, "fetched")

    return None
