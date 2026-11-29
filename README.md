Write `dataset_manifest.jsonl` in this directory.

The pipeline uses Bioverse **D_AFCATH**: `ProteinInvBenchAdapter` followed by
`ResolveCathDomain`, `ProjectRangesThroughSifts`, `AttachAlphaFoldStructure`,
`ReplaceWithStructureFile`, `CropResiduesToRanges`, and `ShuffleWithinSplit`
(see `datasets/D_AFCATH.yaml`).

The inputs are the fixed 100-chain subsample under `raw/` (see `raw/subsample.json`).

```bash
pip install -e ../bioverse
python scripts/build_dataset_manifest.py
```
