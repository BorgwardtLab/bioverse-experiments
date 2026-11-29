Write dataset_manifest.jsonl in this directory.
The inputs are the fixed 100-chain subsample in raw/.
See raw/subsample.json for the draw.

## Approach

This recreates the ProteinInvBench CATH 4.2 dataset on AlphaFold structures as
a [Bioverse](https://github.com/BorgwardtLab/bioverse) dataset: an adapter
followed by a chain of transforms. The implementation lives in the sibling
`bioverse` clone as the `D_AFCATH` dataset config
(`bioverse/bioverse/datasets/D_AFCATH.yaml`):

- `ProteinInvBenchAdapter` loads the ProteinInvBench CATH 4.2 chain set and
  split (`validation` renamed to `val`) from `raw/ProteinInvBench/`.
- `ResolveCathDomain` resolves each chain's CATH 4.2 domain and its SEQRES
  residue ranges from `raw/CATH/v4_2_0/`.
- `ProjectRangesThroughSifts` projects those SEQRES ranges through SIFTS
  (`raw/SIFTS/pdb_chain_uniprot.csv`) onto UniProt residue numbers —
  AlphaFold's own residue numbering.
- `AttachAlphaFoldStructure` picks the AlphaFold Swiss-Prot v4 structure for
  that UniProt accession, preferring the file under
  `raw/AlphaFoldDB/v4/swissprot_pdb/` and otherwise an AlphaFold API fetch
  (cached under `raw/AlphaFoldDB/api/`).
- `ReplaceWithStructureFile` parses that AlphaFold structure.
- `CropResiduesToRanges` crops it to the UniProt ranges from the SIFTS
  projection.

A chain is dropped if any step cannot resolve it (no CATH domain, no
UniProt mapping, or no AlphaFold structure).

Run `python scripts/build_manifest.py` to release the dataset and write
`dataset_manifest.jsonl` (requires `pip install -e ../bioverse`, i.e. the
sibling `bioverse` clone with the `D_AFCATH` dataset).
