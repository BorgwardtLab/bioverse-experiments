Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

Build the manifest with the `proteininvbench_alphafold` package:

```bash
pip install -e .
PYTHONPATH=src python -m proteininvbench_alphafold.build
```
