Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 100-chain subsample in raw/.
See raw/subsample.json for the draw.

## Building the manifest

The dataset is implemented in Bioverse as the `D_AFCATH` dataset config
(`bioverse/datasets/D_AFCATH.yaml` in the sibling `bioverse` checkout): the
`ProteinInvBenchAdapter` followed by a chain of transforms
(`ResolveCathDomain`, `ProjectRangesThroughSifts`, `AttachAlphaFoldStructure`,
`ReplaceWithStructureFile`, `CropResiduesToRanges`). Install Bioverse from
the sibling checkout, then run the build script:

```bash
pip install -e ../bioverse
python scripts/build_dataset_manifest.py
```

This releases `D_AFCATH` from the fixed subsample under `raw/` (reading
local files only; it reaches the AlphaFold API only for accessions not
already cached under `raw/AlphaFoldDB/`) and writes `dataset_manifest.jsonl`
at the repository root, one JSON object per surviving chain:

```json
{"domain_id": "12as.A", "split": "train", "uniprot": "P00963", "sequence": "...", "ranges": [[1, 330]]}
```
