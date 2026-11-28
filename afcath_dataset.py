from __future__ import annotations

import json

import awkward as ak
import numpy as np

from bioverse.adapter import Adapter
from bioverse.data import Assets, Split
from bioverse.utilities import IteratorWithLength, batched, config, interleave


class AfcathSubsampleAdapter(Adapter):
    """Read the fixed local ProteinInvBench CATH 4.2 subsample from ``raw/``."""

    @classmethod
    def download(cls):
        root = config.raw_path / "ProteinInvBench" / "data" / "cath4.2"
        chain_set_path = root / "chain_set.jsonl"
        split_path = root / "chain_set_splits.json"
        if not chain_set_path.is_file() or not split_path.is_file():
            raise FileNotFoundError(
                "Expected ProteinInvBench inputs under raw/ProteinInvBench/data/cath4.2"
            )

        split_payload = json.loads(split_path.read_text())
        split_lookup = {
            name: split_name
            for raw_name, split_name in (
                ("train", "train"),
                ("validation", "val"),
                ("test", "test"),
            )
            for name in split_payload.get(raw_name, [])
        }

        proteins = []
        split_labels = []
        for line in chain_set_path.read_text().splitlines():
            item = json.loads(line)
            split_name = split_lookup.get(item["name"])
            if split_name is None:
                continue
            proteins.append(item)
            split_labels.append(split_name)

        def generator():
            for item in proteins:
                atom_pos = np.array(
                    interleave(
                        item["coords"]["N"],
                        item["coords"]["CA"],
                        item["coords"]["C"],
                        item["coords"]["O"],
                    )
                )
                atom_label = np.array(["N", "CA", "C", "O"] * len(item["seq"]))
                atom_mask = ~np.any(np.isnan(atom_pos), axis=-1)
                atom_counts = ak.sum(ak.unflatten(atom_mask, 4), axis=-1)
                atom_pos_unflat = ak.unflatten(atom_pos[atom_mask], atom_counts)
                atom_label_unflat = ak.unflatten(atom_label[atom_mask], atom_counts)
                residue_label = np.array(list(item["seq"]))
                data = {
                    "molecule_id": [[item["name"]]],
                    "molecule_cath": [[item["CATH"]]],
                    "residue_label": [[[residue_label]]],
                    "atom_pos": [[[atom_pos_unflat]]],
                    "atom_label": [[[atom_label_unflat]]],
                }
                yield ak.Record(data)

        return (
            batched(IteratorWithLength(generator(), len(proteins))),
            Split({"AFCATH_scene_split": split_labels}, default="AFCATH_scene_split"),
            Assets({}),
        )
