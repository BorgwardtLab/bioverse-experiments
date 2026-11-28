ProteinInvBench CATH 4.2 domains on cropped AlphaFold Swiss-Prot v4 structures.

## Build

```bash
export BIOVERSE_RAWDATA_ROOT="$PWD/raw"
python3 build_manifest.py
```

This runs `ProteinInvBenchAdapter` plus the `D_AFCATH` transform chain
(`ResolveCathDomain`, `ProjectRangesThroughSifts`, `AttachAlphaFoldStructure`,
`ReplaceWithStructureFile`, `CropResiduesToRanges`) and writes
`dataset_manifest.jsonl`.

The inputs for this run are the small fixture in `raw/`.
