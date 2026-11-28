Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

## Build

```bash
pip install -e .
build-cath-af-manifest --raw raw --output dataset_manifest.jsonl
```

The `cath_afbench` package maps each ProteinInvBench chain to its CATH 4.2 SEQRES
domain (closest sequence length when multiple domains exist), projects residue
ranges through SIFTS onto UniProt numbering, and crops the matching AlphaFold
Swiss-Prot v4 structure (with API fallback when local files are absent).
