Write `dataset_manifest.jsonl` in this directory.

The inputs are the fixed 100-chain subsample in `raw/`. See `raw/subsample.json` for the draw.

## Build

Install [Bioverse](https://github.com/BorgwardtLab/bioverse) and run:

```bash
python3 scripts/build_dataset_manifest.py
```

The dataset is defined in `datasets/D_PIACAF.yaml` as `ProteinInvBenchAdapter` plus transforms
(`ResolveCathDomain`, `ProjectRangesThroughSifts`, `AttachAlphaFoldStructure`,
`ReplaceWithStructureFile`, `CropResiduesToRanges`). The script runs that pipeline against `raw/`
and writes one JSON object per retained chain to `dataset_manifest.jsonl`.