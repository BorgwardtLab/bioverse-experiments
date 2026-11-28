Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

## `cath_af_manifest`

A small, dependency-light Python package (stdlib + numpy only; no bioverse,
no biopython) that recreates the ProteinInvBench CATH 4.2 dataset on
AlphaFold structures from the inputs in `raw/`.

Install and run:

```bash
pip install -e .
python -m cath_af_manifest.cli
# or, equivalently: build-cath-af-manifest
```

This reads the fixed subsample under `raw/` and writes `dataset_manifest.jsonl`
at the repository root. Pass `--no-network` to skip the AlphaFold API
fallback (chains whose structure isn't already cached under `raw/` are then
dropped instead of fetched). Run `python -m cath_af_manifest.cli --help` for
all options, and `python -m unittest discover -s tests` for the test suite.

Pipeline, per ProteinInvBench chain:

1. Resolve the CATH 4.2 domain(s) covering that PDB chain's SEQRES numbering
   (`raw/CATH/.../cath-domain-boundaries-seqreschopping-v4_2_0.txt`).
2. Project those SEQRES positions onto UniProt residue numbers via SIFTS
   (`raw/SIFTS/pdb_chain_uniprot.csv`).
3. Resolve the UniProt accession's AlphaFold Swiss-Prot v4 structure: a
   local file under `raw/AlphaFoldDB/v4/swissprot_pdb` or
   `raw/AlphaFoldDB/api`, falling back to the live AlphaFold API.
4. Crop that structure's sequence to the projected UniProt ranges.

A chain is dropped, never faked, the moment any step fails to resolve: no
CATH domain, no UniProt accession/overlap, or no AlphaFold structure (with
the current `raw/` snapshot and network access, 70 of the 80 chains
resolve).
