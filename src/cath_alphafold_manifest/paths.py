from pathlib import Path


def repo_root(root: Path | None = None) -> Path:
    if root is not None:
        return root.resolve()
    return Path.cwd().resolve()


def raw_dir(root: Path) -> Path:
    return root / "raw"


def chain_set_path(root: Path) -> Path:
    return raw_dir(root) / "ProteinInvBench/data/cath4.2/chain_set.jsonl"


def splits_path(root: Path) -> Path:
    return raw_dir(root) / "ProteinInvBench/data/cath4.2/chain_set_splits.json"


def sifts_path(root: Path) -> Path:
    return raw_dir(root) / "SIFTS/pdb_chain_uniprot.csv"


def cath_boundaries_path(root: Path) -> Path:
    return (
        raw_dir(root)
        / "CATH/v4_2_0/cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )


def local_alphafold_pdb(root: Path, uniprot: str) -> Path:
    return (
        raw_dir(root)
        / "AlphaFoldDB/v4/swissprot_pdb"
        / f"AF-{uniprot}-F1-model_v4.pdb"
    )


def api_cache_alphafold_pdb(root: Path, uniprot: str) -> Path:
    return raw_dir(root) / "AlphaFoldDB/api" / f"AF-{uniprot}-F1-model_v4.pdb"