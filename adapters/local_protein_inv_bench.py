"""ProteinInvBench adapter that reads pre-staged raw files (no remote download)."""

import awkward as ak
import numpy as np

from bioverse.adapter import Adapter
from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.data import Assets, Split
from bioverse.utilities import (
    IteratorWithLength,
    batched,
    config,
    interleave,
    load,
    progressbar,
)


class LocalProteinInvBenchAdapter(Adapter):
    """Load ProteinInvBench CATH 4.2 chains from ``config.raw_path`` only."""

    @classmethod
    def download(cls, sort: bool = True):
        path = config.raw_path / "ProteinInvBench"
        split_lookup = load(path / "data" / "cath4.2" / "chain_set_splits.json")
        split_lookup = {
            v: ["train", "val", "test"][i]
            for i, k in enumerate(["train", "validation", "test"])
            for v in split_lookup[k]
        }
        proteins = load(path / "data" / "cath4.2" / "chain_set.jsonl")
        proteins = np.array([item for item in proteins if item["name"] in split_lookup])
        split = np.array([split_lookup[item["name"]] for item in proteins])

        if sort:
            sort_index = np.argsort(np.ravel(split))
            proteins = proteins[sort_index]
            split = split[sort_index]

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
                atom_pos = ak.unflatten(atom_pos[atom_mask], atom_counts)
                atom_label = ak.unflatten(atom_label[atom_mask], atom_counts)
                residue_label = np.array([aa for aa in item["seq"]])
                data = {
                    "molecule_id": [[item["name"]]],
                    "molecule_cath": [[item["CATH"]]],
                    "residue_label": [[[residue_label]]],
                    "atom_pos": [[[atom_pos]]],
                    "atom_label": [[[atom_label]]],
                }
                yield ak.Record(data)

        batches = batched(IteratorWithLength(generator(), len(proteins)))
        return (
            batches,
            Split(
                {"ProteinInvBench_scene_split": split},
                default="ProteinInvBench_scene_split",
            ),
            Assets({}),
        )


# Re-export for parity with the upstream adapter module.
__all__ = ["LocalProteinInvBenchAdapter", "ProteinInvBenchAdapter"]