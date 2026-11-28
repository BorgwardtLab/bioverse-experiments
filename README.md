Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

## Regenerating `dataset_manifest.jsonl`

`dataset_manifest.jsonl` is built from the `D_AFCATH` Bioverse dataset
(`bioverse/datasets/D_AFCATH.yaml` in the `bioverse` repository): the
`ProteinInvBenchAdapter` followed by the `ResolveCathDomain ->
ProjectRangesThroughSifts -> AttachAlphaFoldStructure ->
ReplaceWithStructureFile -> CropResiduesToRanges` transform chain, which
resolves each chain's CATH 4.2 domain, projects its SEQRES boundaries
through SIFTS onto UniProt/AlphaFold residue numbers, and crops the
AlphaFold Swiss-Prot v4 structure to that range.

With `bioverse` installed (`pip install -e /path/to/bioverse`):

```bash
python scripts/build_dataset_manifest.py
```

The script points `BIOVERSE_RAWDATA_ROOT` at this repository's `raw/`
directory so every input is read from the fixed 80-chain subsample already
checked in here; no archive downloads are triggered. A chain whose AlphaFold
structure is present neither locally nor in the pre-fetched API cache under
`raw/AlphaFoldDB/api/` falls back to a live AlphaFold API request, and is
dropped if that also fails.
