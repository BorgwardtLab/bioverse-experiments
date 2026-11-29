# ProteinInvBench CATH 4.2 on AlphaFold (subsample)

This task rebuilds the ProteinInvBench CATH 4.2 benchmark on AlphaFold Swiss-Prot v4 structures using [Bioverse](https://github.com/BorgwardtLab/bioverse): `ProteinInvBenchAdapter` plus transforms for CATH domain resolution, SIFTS projection, AlphaFold attachment, structure replacement, and range cropping.

Inputs are the fixed 100-chain subsample under `raw/` (see `raw/subsample.json`).

## Build

Install Bioverse, then from this directory:

```bash
pip install -e ../bioverse
python3 build_manifest.py
```

Output: `dataset_manifest.jsonl` (one JSON object per retained chain).

Dataset config: `datasets/D_INVC42_AF.yaml`.