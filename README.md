Write `dataset_manifest.jsonl` in this directory.

The inputs are the fixed 100-chain subsample in `raw/`. See `raw/subsample.json` for the draw.

## Build

This task recreates ProteinInvBench CATH 4.2 on AlphaFold using Bioverse:

1. **`adapters/local_protein_inv_bench.py`** — loads chains from staged `raw/ProteinInvBench` (no release download).
2. **`datasets/D_INVC42_AF.yaml`** — adapter plus transforms:
   `ResolveCathDomain` → `ProjectRangesThroughSifts` → `AttachAlphaFoldStructure` →
   `ReplaceWithStructureFile` → `CropResiduesToRanges`.
3. **`build_manifest.py`** — runs that pipeline and writes `dataset_manifest.jsonl`.

```bash
export BIOVERSE_RAWDATA_ROOT="$PWD/raw"
python3 build_manifest.py
```

Requires `bioverse-ml` installed (e.g. `pip install -e ../bioverse`).
