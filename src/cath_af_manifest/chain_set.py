"""Loading of the ProteinInvBench CATH 4.2 chain set and its partition file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List

# ProteinInvBench partition names, mapped onto the manifest's split names.
_SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


@dataclass(frozen=True)
class ChainEntry:
    """A single ProteinInvBench CATH 4.2 chain-set record.

    ``domain_id`` is the ProteinInvBench entry name (``"<pdbid>.<chain>"``,
    e.g. ``"1a22.A"``), kept verbatim for the output manifest.
    """

    domain_id: str
    split: str
    seq_length: int
    pdb_id: str
    chain_id: str

    @property
    def pdb_id_lower(self) -> str:
        return self.pdb_id.lower()


def _split_domain_id(domain_id: str) -> tuple[str, str]:
    pdb_id, chain_id = domain_id.split(".", 1)
    return pdb_id, chain_id


def load_chain_lengths(chain_set_path: Path) -> Dict[str, int]:
    """Map each ProteinInvBench entry name to its SEQRES sequence length."""

    lengths: Dict[str, int] = {}
    with open(chain_set_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            lengths[record["name"]] = len(record["seq"])
    return lengths


def load_splits(splits_path: Path) -> Dict[str, str]:
    """Map each ProteinInvBench entry name to its manifest split name."""

    with open(splits_path, "r", encoding="utf-8") as handle:
        raw_splits = json.load(handle)

    name_to_split: Dict[str, str] = {}
    for raw_split_name, names in raw_splits.items():
        split = _SPLIT_NAME_MAP.get(raw_split_name, raw_split_name)
        for name in names:
            name_to_split[name] = split
    return name_to_split


def iter_chain_entries(chain_set_path: Path, splits_path: Path) -> Iterator[ChainEntry]:
    """Yield one :class:`ChainEntry` per chain present in both input files.

    Only chains that occur in both the chain set and the split file are
    kept, which matches how the fixed 80-chain subsample was drawn.
    """

    lengths = load_chain_lengths(chain_set_path)
    splits = load_splits(splits_path)

    for domain_id, seq_length in lengths.items():
        split = splits.get(domain_id)
        if split is None:
            continue
        pdb_id, chain_id = _split_domain_id(domain_id)
        yield ChainEntry(
            domain_id=domain_id,
            split=split,
            seq_length=seq_length,
            pdb_id=pdb_id,
            chain_id=chain_id,
        )


def load_chain_entries(chain_set_path: Path, splits_path: Path) -> List[ChainEntry]:
    return list(iter_chain_entries(chain_set_path, splits_path))
