from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SeqresSegment:
    start: int
    end: int


def parse_pdb_chain_name(name: str) -> tuple[str, str]:
    """ProteinInvBench name like ``12as.A`` -> (pdb_id, chain_id)."""
    if "." not in name:
        raise ValueError(f"Invalid ProteinInvBench name: {name!r}")
    pdb_id, chain_id = name.split(".", 1)
    return pdb_id.lower(), chain_id.strip()


def cath_domain_key(pdb_id: str, chain_id: str) -> str:
    return f"{pdb_id}{chain_id}"


def parse_seqres_range(range_text: str) -> list[SeqresSegment]:
    """Parse CATH SEQRES boundary strings such as ``1-9`` or ``1-3,10-12``."""
    segments: list[SeqresSegment] = []
    for part in range_text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            # CATH occasionally uses colon-separated discontinuities in one field.
            for sub in part.split(":"):
                segments.extend(parse_seqres_range(sub))
            continue
        match = re.fullmatch(r"(\d+)-(\d+)", part)
        if not match:
            raise ValueError(f"Unrecognized SEQRES range fragment: {part!r}")
        start, end = int(match.group(1)), int(match.group(2))
        if end < start:
            raise ValueError(f"Invalid SEQRES range: {part!r}")
        segments.append(SeqresSegment(start, end))
    return segments


def load_cath_seqres_domains(path: Path) -> dict[tuple[str, str], list[SeqresSegment]]:
    """
  Map (pdb_id, chain_id) to SEQRES segments for the primary CATH domain (``…00``).

  CATH domain ids look like ``12asA00``: pdb + chain + two-digit domain number.
  ProteinInvBench releases the domain structure for that chain; we use domain ``00``.
    """
    domains: dict[tuple[str, str], list[SeqresSegment]] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, range_text = line.split("\t", 1)
            if len(domain_id) < 6:
                continue
            if not domain_id.endswith("00"):
                continue
            pdb_id = domain_id[:4].lower()
            chain_id = domain_id[4]
            key = (pdb_id, chain_id)
            try:
                domains[key] = parse_seqres_range(range_text)
            except ValueError:
                continue
    return domains