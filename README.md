Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 100-chain subsample in raw/.
See raw/subsample.json for the draw.

## Recreating ProteinInvBench CATH 4.2 on AlphaFold structures

`dataset_manifest.jsonl` is produced by `build_manifest.py`, which releases
the `D_CATH42AF` dataset defined in `configs/D_CATH42AF.yaml` through a clone
of [bioverse](https://github.com/BorgwardtLab/bioverse):

- **Adapter**: `ProteinInvBenchAdapter` reads the fixed chain set and split
  under `raw/ProteinInvBench/` (the ProteinInvBench release is not
  downloaded; the ``validation`` partition is renamed ``val``).
- **Transform chain**:
  1. `ResolveCathDomain` — matches each PDB chain to its CATH 4.2 domain and
     SEQRES boundaries (`raw/CATH/`).
  2. `ProjectRangesThroughSifts` — projects those SEQRES ranges through SIFTS
     (`raw/SIFTS/`) onto UniProt residue numbers.
  3. `AttachAlphaFoldStructure` — picks the AlphaFold Swiss-Prot v4 file for
     the resolved UniProt accession, preferring the local copy under
     `raw/AlphaFoldDB/v4/swissprot_pdb/` and otherwise the AlphaFold API
     (cached under `raw/AlphaFoldDB/api/`).
  4. `ReplaceWithStructureFile` — loads that AlphaFold structure's own
     residue numbering (UniProt numbers).
  5. `CropResiduesToRanges` — crops the AlphaFold structure to the mapped
     UniProt ranges.

  Chains that fail to resolve a domain, a UniProt accession, or an AlphaFold
  structure at any step are dropped.

To regenerate the manifest:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ../bioverse  # path to a bioverse checkout
python3 build_manifest.py
```

`build_manifest.py` points bioverse's raw-data and dataset roots at this
repository's `raw/` and `.bioverse/` directories via environment variables,
so only the fixed subsample under `raw/` is ever read.
