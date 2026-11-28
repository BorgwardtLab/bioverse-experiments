Write `dataset_manifest.jsonl` in this directory.

The inputs are the fixed 80-chain ProteinInvBench CATH 4.2 subsample in `raw/`
(see `raw/subsample.json` for the draw). The pipeline is Bioverse `D_AFCATH`:
`ProteinInvBenchAdapter` plus `ResolveCathDomain`, `ProjectRangesThroughSifts`,
`AttachAlphaFoldStructure`, `ReplaceWithStructureFile`, and `CropResiduesToRanges`.

```bash
export BIOVERSE_RAWDATA_ROOT="$(pwd)/raw"
python3 build_manifest.py
```

Install Bioverse from the sibling `bioverse` checkout (`pip install -e ../bioverse`)
before running the build.
