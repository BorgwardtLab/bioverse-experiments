Write `dataset_manifest.jsonl` in this directory.
The inputs for this run are the small fixture in `raw/`.

Build the manifest with the installed package:

```bash
pip install -e .
python -m cath_alphafold_manifest.build --root .
```
