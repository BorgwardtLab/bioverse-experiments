"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

This package rebuilds the ProteinInvBench CATH 4.2 chain set using
AlphaFold Swiss-Prot v4 structures instead of the original experimental
PDB coordinates.

For every chain shipped in ``raw/ProteinInvBench/data/cath4.2/chain_set.jsonl``
we:

1. Keep the chain's ProteinInvBench train/validation/test partition
   (written out as ``train``/``val``/``test``).
2. Resolve the CATH 4.2 domain(s) covering that PDB chain from the CATH
   domain boundary file (SEQRES numbering).
3. Project the SEQRES boundaries through SIFTS onto UniProt residue
   numbers.
4. Crop the AlphaFold Swiss-Prot v4 structure for that UniProt accession
   to the projected residue ranges (using the local structure file when
   present, otherwise fetching it from the AlphaFold API).

Chains for which no CATH domain, no UniProt accession, or no AlphaFold
structure can be resolved are dropped.
"""

from .pipeline import build_manifest, DroppedChain, ManifestRow

__all__ = ["build_manifest", "DroppedChain", "ManifestRow"]
