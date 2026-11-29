Write `dataset_manifest.jsonl` in this directory.
The inputs are the fixed 100-chain subsample in `raw/`.
See `raw/subsample.json` for the draw.

Regenerate the manifest with Bioverse (`ProteinInvBenchAdapter` + transforms in
`D_AFCATH.yaml`):

```bash
pip install -e ../bioverse
python3 build_dataset_manifest.py
```

Set `BIOVERSE_RAWDATA_ROOT` to `raw/` (the script does this by default).
