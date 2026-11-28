# ProteinInvBench CATH 4.2 on AlphaFold

Recreates the ProteinInvBench CATH 4.2 dataset, but on AlphaFold structures
instead of the original PDB-deposited coordinates.

ProteinInvBench's CATH 4.2 chain set names its entries as PDB chains (e.g.
`1a22.A`), and each entry's released structure is really the CATH 4.2
domain (or union of domains) carved out of that chain. This package, for
every chain in the chain set shipped under `raw/`:

1. resolves the CATH 4.2 domain(s) for that chain and merges their SEQRES
   boundaries,
2. projects those SEQRES boundaries through SIFTS onto UniProt residue
   numbers (only accepting SIFTS rows whose SEQRES and UniProt spans agree
   in length -- a mismatch means SIFTS collapsed an internal insertion or
   deletion into the row and a single offset can't be trusted),
3. resolves the AlphaFold Swiss-Prot v4 structure for the projected UniProt
   accession, using the locally shipped copy when present and otherwise
   fetching it from the AlphaFold API, and
4. crops that structure to the projected UniProt residue ranges, reading
   the final sequence off the cropped structure itself.

A chain is dropped (no row emitted) whenever its domain, UniProt accession,
or AlphaFold structure cannot be resolved.

## Inputs

All inputs are read from `raw/` at the repository root -- a fixed 80-chain
subsample of ProteinInvBench CATH 4.2 (see `raw/subsample.json`). Nothing
is downloaded except, when necessary, individual missing AlphaFold
structures from the AlphaFold API (`raw/AlphaFoldDB/api/` already ships
every structure that's actually resolvable for this subsample, so by
default no network access is needed to reproduce `dataset_manifest.jsonl`).

## Usage

```bash
pip install -e .
cath-af-manifest --verbose
```

This writes `dataset_manifest.jsonl` at the repository root: one JSON
object per line, with no surrounding list and no comment lines:

```json
{"domain_id": "1a22.A", "split": "train", "uniprot": "P01241", "sequence": "...", "ranges": [[27, 217]]}
```

Useful flags (see `cath-af-manifest --help`):

- `--raw-dir PATH` -- input directory (default: `raw/` at the repo root).
- `--out PATH` -- output manifest path (default: `dataset_manifest.jsonl`
  at the repo root).
- `--no-fetch` -- never fetch missing AlphaFold structures from the live
  API; just drop those chains.
- `--verbose` -- log every dropped chain and its reason.

## Development

```bash
pip install -e ".[test]"
pytest
```
