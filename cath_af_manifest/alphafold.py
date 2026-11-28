"""Resolve AlphaFold structures for UniProt accessions.

Resolution order, matching the task's requirement exactly:

1. The local AlphaFold Swiss-Prot v4 archive copy shipped in
   ``raw/AlphaFoldDB/v4/swissprot_pdb/`` is used when present.
2. Otherwise the structure is fetched from the AlphaFold API
   (https://alphafold.ebi.ac.uk/api/prediction/<accession>). A copy of
   anything fetched this way is cached under
   ``raw/AlphaFoldDB/api/`` (where a handful of structures needed by
   this fixed subsample are already pre-cached) so repeated runs do not
   re-hit the network.

If neither source has a structure for the accession, resolution fails
and the caller is expected to drop the chain.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from .pdb_parser import parse_ca_residues

logger = logging.getLogger(__name__)

ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
_REQUEST_TIMEOUT_SECONDS = 30

# AlphaFold DB has, since the Swiss-Prot v4 bulk archive was produced,
# expanded to cover additional, non-UniProt-canonical providers (e.g.
# viral sequence databases) whose files are served under an opaque
# internal model id rather than "AF-<accession>-F1-model_v<N>.pdb". Only
# the canonical, accession-named files are the same family of per-UniProt
# -accession monomer model as the Swiss-Prot v4 archive, so that is what
# we accept from the live API as a substitute for a missing local file.
_CANONICAL_PDB_URL_RE = re.compile(r"/AF-(?P<accession>[A-Za-z0-9]+)-F1-model_v\d+\.pdb$")


@dataclass(frozen=True)
class AlphaFoldStructure:
    accession: str
    source: str  # "local_v4" | "api_cache" | "api_fetch"
    path: Path
    residues: Dict[int, str]  # UniProt residue number -> one-letter code

    def covers(self, ranges) -> bool:
        return all(
            pos in self.residues for lo, hi in ranges for pos in range(lo, hi + 1)
        )

    def crop(self, ranges) -> str:
        letters = []
        for lo, hi in ranges:
            for pos in range(lo, hi + 1):
                letters.append(self.residues[pos])
        return "".join(letters)


class AlphaFoldResolver:
    """Resolves AlphaFold structures from the local/cached raw inputs.

    An on-disk cache of anything fetched from the network is kept so
    that re-running the pipeline against the same raw/ directory never
    needs the network twice for the same accession.
    """

    def __init__(
        self,
        v4_swissprot_dir: Path,
        api_cache_dir: Path,
        allow_network: bool = True,
        chain_id: str = "A",
    ):
        self._v4_dir = v4_swissprot_dir
        self._api_cache_dir = api_cache_dir
        self._allow_network = allow_network
        self._chain_id = chain_id
        self._cache: Dict[str, Optional[AlphaFoldStructure]] = {}

    def resolve(self, accession: str) -> Optional[AlphaFoldStructure]:
        if accession in self._cache:
            return self._cache[accession]
        structure = self._resolve_uncached(accession)
        self._cache[accession] = structure
        return structure

    def _resolve_uncached(self, accession: str) -> Optional[AlphaFoldStructure]:
        local_path = self._v4_dir / f"AF-{accession}-F1-model_v4.pdb.gz"
        if local_path.is_file():
            with gzip.open(local_path, "rt", encoding="utf-8") as fh:
                text = fh.read()
            return self._build(accession, "local_v4", local_path, text)

        cached_path = self._find_api_cache(accession)
        if cached_path is not None:
            text = cached_path.read_text(encoding="utf-8")
            return self._build(accession, "api_cache", cached_path, text)

        if not self._allow_network:
            return None

        fetched = self._fetch_from_api(accession)
        if fetched is None:
            return None
        filename, text = fetched
        cache_path = self._api_cache_dir / filename
        try:
            self._api_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
        except OSError:
            logger.warning("Could not cache fetched structure for %s", accession)
        return self._build(accession, "api_fetch", cache_path, text)

    def _find_api_cache(self, accession: str) -> Optional[Path]:
        if not self._api_cache_dir.is_dir():
            return None
        matches = sorted(self._api_cache_dir.glob(f"AF-{accession}-F1-model_v*.pdb"))
        return matches[0] if matches else None

    def _build(
        self, accession: str, source: str, path: Path, pdb_text: str
    ) -> AlphaFoldStructure:
        residues = parse_ca_residues(pdb_text, chain_id=self._chain_id)
        return AlphaFoldStructure(
            accession=accession, source=source, path=path, residues=residues
        )

    def _fetch_from_api(self, accession: str) -> Optional[tuple]:
        api_url = ALPHAFOLD_API_URL.format(accession=accession)
        try:
            with urllib.request.urlopen(
                api_url, timeout=_REQUEST_TIMEOUT_SECONDS
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError):
            logger.info("AlphaFold API has no entry for %s", accession)
            return None

        pdb_url = None
        for entry in payload or []:
            candidate = entry.get("pdbUrl") or ""
            match = _CANONICAL_PDB_URL_RE.search(candidate)
            if match and match.group("accession") == accession:
                pdb_url = candidate
                break
        if pdb_url is None:
            logger.info(
                "AlphaFold API has no canonical Swiss-Prot-style model for %s", accession
            )
            return None

        try:
            with urllib.request.urlopen(
                pdb_url, timeout=_REQUEST_TIMEOUT_SECONDS
            ) as response:
                raw_bytes = response.read()
                content_encoding = response.headers.get("Content-Encoding", "")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            logger.warning("Failed to download AlphaFold structure for %s", accession)
            return None

        if "gzip" in content_encoding.lower() or raw_bytes[:2] == b"\x1f\x8b":
            raw_bytes = gzip.decompress(raw_bytes)
        text = raw_bytes.decode("utf-8")

        filename = pdb_url.rsplit("/", 1)[-1]
        return filename, text
