"""Build ProteinInvBench CATH 4.2 dataset manifests on AlphaFold structures."""

from cath_alphafold_manifest.builder import build_manifest

__all__ = ["build_manifest"]