"""Loaders for the ProteinInvBench CATH 4.2 chain set shipped in ``raw/``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List

# ProteinInvBench spells the validation partition "validation" in
# chain_set_splits.json; the task asks us to write it out as "val".
_SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


@dataclass(frozen=True)
class Chain:
    """A single ProteinInvBench chain-set entry."""

    domain_id: str  # e.g. "1a22.A" -- "<pdbid>.<chain>"
    pdb_id: str
    chain_id: str
    seq: str
    split: str  # normalized to "train" / "val" / "test"

    @property
    def length(self) -> int:
        return len(self.seq)


def _split_domain_id(name: str) -> tuple:
    pdb_id, _, chain_id = name.partition(".")
    if not chain_id:
        raise ValueError(f"Chain name {name!r} is not of the form '<pdbid>.<chain>'")
    return pdb_id, chain_id


def load_chain_splits(splits_path: Path) -> Dict[str, str]:
    """Return a mapping of ``domain_id -> normalized split name``."""
    with open(splits_path, "r", encoding="utf-8") as fh:
        raw_splits = json.load(fh)

    domain_id_to_split: Dict[str, str] = {}
    for raw_split_name, names in raw_splits.items():
        split_name = _SPLIT_NAME_MAP.get(raw_split_name, raw_split_name)
        for name in names:
            domain_id_to_split[name] = split_name
    return domain_id_to_split


def iter_chains(chain_set_path: Path, splits_path: Path) -> Iterator[Chain]:
    """Yield every chain in ``chain_set.jsonl`` tagged with its partition.

    Chains that are present in ``chain_set.jsonl`` but missing from the
    split file (and vice versa) are skipped -- the task only requires us
    to keep the ProteinInvBench partition, which means a chain must
    belong to exactly one partition.
    """
    domain_id_to_split = load_chain_splits(splits_path)

    with open(chain_set_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            name = record["name"]
            split = domain_id_to_split.get(name)
            if split is None:
                continue
            pdb_id, chain_id = _split_domain_id(name)
            yield Chain(
                domain_id=name,
                pdb_id=pdb_id,
                chain_id=chain_id,
                seq=record["seq"],
                split=split,
            )


def load_chains(chain_set_path: Path, splits_path: Path) -> List[Chain]:
    return list(iter_chains(chain_set_path, splits_path))
