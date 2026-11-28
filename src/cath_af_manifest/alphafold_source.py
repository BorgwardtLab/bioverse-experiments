"""Resolution of AlphaFold Swiss-Prot v4 structures by UniProt accession.

Resolution order for a given accession:

1. The local AlphaFold Swiss-Prot v4 bulk archive directory
   (``raw/AlphaFoldDB/v4/swissprot_pdb``), gzip-compressed PDB files.
2. A local AlphaFold API response cache (``raw/AlphaFoldDB/api`` and/or a
   writable fetch cache directory), plain-text PDB files.
3. The public AlphaFold API, as a last resort, when network access is
   permitted. A successful fetch is written into the fetch cache so repeat
   runs do not need the network again.

Any accession that cannot be resolved by any of these raises
:class:`AlphaFoldResolutionError`; callers are expected to drop the
corresponding chain rather than invent a structure.
"""

from __future__ import annotations

import gzip
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .pdb_struct import parse_seqres_sequence

API_PREDICTION_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
DEFAULT_TIMEOUT_SECONDS = 30.0


class AlphaFoldResolutionError(Exception):
    """Raised when no AlphaFold structure can be found for an accession."""


def _read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def _find_local_file(directory: Path, accession: str) -> Optional[Path]:
    if not directory.is_dir():
        return None
    matches = sorted(directory.glob(f"AF-{accession}-F1-model_v*.pdb*"))
    return matches[0] if matches else None


def _maybe_gunzip(raw_bytes: bytes) -> bytes:
    if raw_bytes[:2] == b"\x1f\x8b":
        return gzip.decompress(raw_bytes)
    return raw_bytes


def _fetch_prediction_metadata(accession: str, timeout: float) -> dict:
    url = API_PREDICTION_URL.format(accession=accession)
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not payload:
        raise AlphaFoldResolutionError(f"AlphaFold API returned no entries for {accession}")
    return payload[0]


def _fetch_pdb_text(pdb_url: str, timeout: float) -> str:
    with urllib.request.urlopen(pdb_url, timeout=timeout) as response:
        raw_bytes = response.read()
    return _maybe_gunzip(raw_bytes).decode("utf-8")


@dataclass
class AlphaFoldSource:
    """Looks up (and, if needed, fetches) AlphaFold structures by accession."""

    v4_dir: Path
    api_cache_dir: Path
    fetch_cache_dir: Optional[Path] = None
    allow_network: bool = True
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    # Populated as resolution proceeds, for reporting purposes.
    resolutions: dict = field(default_factory=dict)

    def _local_dirs(self) -> List[Path]:
        dirs = [self.v4_dir, self.api_cache_dir]
        if self.fetch_cache_dir is not None:
            dirs.append(self.fetch_cache_dir)
        return dirs

    def _find_local(self, accession: str) -> Optional[Path]:
        for directory in self._local_dirs():
            found = _find_local_file(directory, accession)
            if found is not None:
                return found
        return None

    def _fetch_remote(self, accession: str) -> str:
        if not self.allow_network:
            raise AlphaFoldResolutionError(
                f"No local AlphaFold structure for {accession} and network access is disabled"
            )
        try:
            metadata = _fetch_prediction_metadata(accession, self.timeout)
            pdb_url = metadata["pdbUrl"]
            pdb_text = _fetch_pdb_text(pdb_url, self.timeout)
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, ValueError, TimeoutError) as exc:
            raise AlphaFoldResolutionError(
                f"Could not fetch AlphaFold structure for {accession} from the API: {exc}"
            ) from exc

        if self.fetch_cache_dir is not None:
            self.fetch_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = self.fetch_cache_dir / f"AF-{accession}-F1-model_v6.pdb"
            cache_path.write_text(pdb_text, encoding="utf-8")

        return pdb_text

    def get_sequence(self, accession: str) -> str:
        """Return the UniProt-numbered (1-indexed) sequence for ``accession``."""

        local_path = self._find_local(accession)
        if local_path is not None:
            self.resolutions[accession] = f"local:{local_path}"
            pdb_text = _read_text(local_path)
        else:
            pdb_text = self._fetch_remote(accession)
            self.resolutions[accession] = "api"

        return parse_seqres_sequence(pdb_text)
