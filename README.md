Write `dataset_manifest.jsonl` in this directory.

The inputs are the fixed 80-chain subsample in `raw/`. See `raw/subsample.json` for the draw.

## Build the manifest

```bash
pip install -e .
python3 -m afcath_manifest
```

This reads `raw/`, uses local Swiss-Prot AlphaFold v4 structures when present, and fetches missing accessions from the AlphaFold API into `raw/AlphaFoldDB/api/`.
