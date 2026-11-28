"""Load the ProteinInvBench CATH 4.2 chain set and its train/val/test split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: ProteinInvBench's split file names its partitions this way.
_SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


@dataclass(frozen=True)
class ChainEntry:
    """One ProteinInvBench CATH 4.2 chain entry."""

    name: str  # e.g. "1a22.A" -- "<pdb-id>.<chain-id>"
    split: str  # one of "train", "val", "test"

    @property
    def pdb_id(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def chain_id(self) -> str:
        return self.name.split(".", 1)[1]


def load_chain_entries(proteininvbench_dir: Path) -> list[ChainEntry]:
    """Load every chain name and its renamed split from the shipped chain set.

    ``proteininvbench_dir`` is expected to contain ``chain_set.jsonl`` and
    ``chain_set_splits.json`` (``raw/ProteinInvBench/data/cath4.2`` in this
    repository). The split file is the source of truth for the partition
    assignment; ``chain_set.jsonl`` is used only to sanity-check that both
    files agree on which chains exist.
    """
    splits_path = proteininvbench_dir / "chain_set_splits.json"
    chain_set_path = proteininvbench_dir / "chain_set.jsonl"

    with splits_path.open() as fh:
        raw_splits = json.load(fh)

    entries: list[ChainEntry] = []
    seen: set[str] = set()
    for raw_split_name, names in raw_splits.items():
        split = _SPLIT_NAME_MAP.get(raw_split_name, raw_split_name)
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            entries.append(ChainEntry(name=name, split=split))

    chain_set_names: set[str] = set()
    with chain_set_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            chain_set_names.add(record["name"])

    missing_from_chain_set = seen - chain_set_names
    missing_from_splits = chain_set_names - seen
    if missing_from_chain_set or missing_from_splits:
        raise ValueError(
            "chain_set.jsonl and chain_set_splits.json disagree on chain "
            f"membership: {len(missing_from_chain_set)} split names are "
            f"missing from chain_set.jsonl ({sorted(missing_from_chain_set)[:5]}...), "
            f"{len(missing_from_splits)} chain_set.jsonl names are missing "
            f"from the split file ({sorted(missing_from_splits)[:5]}...)"
        )

    return entries
