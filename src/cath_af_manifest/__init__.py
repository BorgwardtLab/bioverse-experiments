"""Recreate the ProteinInvBench CATH 4.2 dataset on AlphaFold structures.

This package resolves, for every PDB chain in the ProteinInvBench CATH 4.2
chain set, the CATH 4.2 domain(s) that chain was derived from, projects the
domain's SEQRES residue boundaries through SIFTS onto UniProt residue
numbers, and crops the AlphaFold Swiss-Prot v4 structure of the resolved
UniProt accession to those residue ranges.

See :mod:`cath_af_manifest.build` for the orchestration entry point and
:mod:`cath_af_manifest.cli` for the command line interface.
"""

from cath_af_manifest.build import BuildResult, build_manifest

__all__ = ["build_manifest", "BuildResult"]
