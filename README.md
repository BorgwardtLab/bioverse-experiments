Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

Build the manifest with the installed package (from the repository root):

```bash
pip install -e .
python -m cath_alphafold_manifest.cli --repo-root .
```
