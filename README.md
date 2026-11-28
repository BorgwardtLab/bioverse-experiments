Write `dataset_manifest.jsonl` in this directory.

The inputs are the fixed 80-chain subsample in `raw/` (see `raw/subsample.json`
for the draw). The manifest is produced with the Bioverse `D_AFCATH` adapter and
transform chain:

```bash
export BIOVERSE_RAWDATA_ROOT="$(pwd)/raw"
PYTHONPATH=/path/to/bioverse python3 scripts/build_dataset_manifest.py
```

Each row maps a ProteinInvBench chain to a CATH 4.2 domain segment on the matching
AlphaFold Swiss-Prot v4 structure (local file or API fallback).
