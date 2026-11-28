Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 80-chain subsample in raw/.
See raw/subsample.json for the draw.

## Recreating `dataset_manifest.jsonl`

The `cath_af_manifest` package (pure standard library + `numpy`, no
`bioverse`, no Biopython) rebuilds the manifest from the fixed inputs
under `raw/`:

```bash
python3 -m cath_af_manifest
# or, after an editable install:
pip install -e .
cath-af-manifest
```

For every chain in `raw/ProteinInvBench/data/cath4.2/chain_set.jsonl` the
pipeline:

1. Keeps the chain's ProteinInvBench partition (`train`/`validation`/`test`
   from `chain_set_splits.json`, written out as `train`/`val`/`test`).
2. Resolves every CATH 4.2 domain defined on that PDB chain from
   `raw/CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt`
   (SEQRES numbering), unioning multi-domain chains back together.
3. Projects those SEQRES boundaries onto UniProt residue numbers using
   `raw/SIFTS/pdb_chain_uniprot.csv`.
4. Crops the AlphaFold Swiss-Prot v4 structure for that UniProt accession
   to the projected residue ranges, preferring the local copy under
   `raw/AlphaFoldDB/v4/swissprot_pdb/`, falling back to a cached/fetched
   copy under `raw/AlphaFoldDB/api/` (fetching from the AlphaFold API
   only when neither is already present).

A chain is dropped (not written as a row) when no CATH domain, no
UniProt accession, or no AlphaFold structure can be resolved for it.
Run `python3 -m unittest discover -s tests` to run the test suite.
