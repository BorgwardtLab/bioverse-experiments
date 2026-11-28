from __future__ import annotations

import awkward as ak
import numpy as np

from bioverse.adapter import Adapter
from bioverse.data import Assets, Split
from bioverse.utilities import IteratorWithLength, batched, config, interleave, load


class LocalProteinInvBenchCath42Adapter(Adapter):
    """Wrap the task repository's fixed ProteinInvBench CATH 4.2 subset."""

    @classmethod
    def download(cls, sort: bool = True):
        subset_path = config.raw_path / "ProteinInvBench" / "data" / "cath4.2"
        split_lookup = load(subset_path / "chain_set_splits.json")
        split_lookup = {
            entry: partition
            for source, partition in (
                ("train", "train"),
                ("validation", "val"),
                ("test", "test"),
            )
            for entry in split_lookup[source]
        }

        proteins = [
            item
            for item in load(subset_path / "chain_set.jsonl")
            if item["name"] in split_lookup
        ]
        split = np.asarray([split_lookup[item["name"]] for item in proteins], dtype=object)

        if sort:
            order = np.argsort(split)
            proteins = [proteins[int(index)] for index in order]
            split = split[order]

        def generator():
            for item in proteins:
                atom_pos = np.asarray(
                    interleave(
                        item["coords"]["N"],
                        item["coords"]["CA"],
                        item["coords"]["C"],
                        item["coords"]["O"],
                    )
                )
                atom_label = np.asarray(["N", "CA", "C", "O"] * len(item["seq"]))
                atom_mask = ~np.any(np.isnan(atom_pos), axis=-1)
                atom_counts = ak.sum(ak.unflatten(atom_mask, 4), axis=-1)
                atom_pos = ak.unflatten(atom_pos[atom_mask], atom_counts)
                atom_label = ak.unflatten(atom_label[atom_mask], atom_counts)
                residue_label = np.asarray(list(item["seq"]))
                yield ak.Record(
                    {
                        "molecule_id": [[item["name"]]],
                        "molecule_cath": [[item["CATH"]]],
                        "residue_label": [[[residue_label]]],
                        "atom_pos": [[[atom_pos]]],
                        "atom_label": [[[atom_label]]],
                    }
                )

        batches = batched(IteratorWithLength(generator(), len(proteins)))
        return (
            batches,
            Split(
                {"ProteinInvBench_scene_split": split},
                default="ProteinInvBench_scene_split",
            ),
            Assets(
                {
                    "subset_root": str(subset_path),
                    "input_count": len(proteins),
                }
            ),
        )
