Write `dataset_manifest.jsonl` in this directory.
The inputs are the fixed 100-chain subsample in `raw/`.
See `raw/subsample.json` for the draw.

## Build

The dataset is defined in `datasets/D_INVC42_AF.yaml`: a local
`ProteinInvBenchChainsAdapter` followed by Bioverse transforms that resolve CATH
4.2 domains, project SEQRES ranges through SIFTS, attach AlphaFold Swiss-Prot v4
structures (local files with API fallback), replace coordinates, and crop to the
domain.

```bash
export BIOVERSE_RAWDATA_ROOT="$PWD/raw"
export BIOVERSE_DATASET_ROOT="$PWD/.datasets"
python3 build_manifest.py
```
