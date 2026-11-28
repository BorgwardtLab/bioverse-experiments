Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

Regenerate the manifest with Bioverse `D_AFCATH` (adapter `ProteinInvBenchAdapter` plus
the CATH, SIFTS, AlphaFold, and crop transforms):

```bash
pip install -e /path/to/bioverse
python build_manifest.py
```
