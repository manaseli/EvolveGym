"""Rosters and fixed split loaders for Ladder A (487), Ladder B (44), and Lattice (15)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd

from evolvegym.paths import METADATA_DIR, SPLITS_DIR


def load_ladder_a_roster() -> pd.DataFrame:
    """Load metadata for all 487 Ladder A single-substitution DMS assays."""
    return pd.read_csv(METADATA_DIR / "ladder_a_datasets.csv")


def load_ladder_a_splits(
    dataset_name: str,
    splits_path: Path | None = None,
) -> dict[str, Any]:
    """Load the 10 fixed nested splits (``n16 ⊂ n80 ⊂ n96 ⊂ n480``) for one Ladder A assay.

    Reads from an extracted directory if ``splits_path`` is a directory, or
    directly from the bundled ``splits/ladder_a_splits.tar.gz`` archive.
    """
    src = Path(splits_path) if splits_path is not None else (SPLITS_DIR / "ladder_a_splits.tar.gz")
    if src.is_dir():
        return json.loads((src / f"{dataset_name}.json").read_text(encoding="utf-8"))
    with tarfile.open(src, "r:gz") as tf:
        member = tf.getmember(f"ladder_a/{dataset_name}.json")
        fh = tf.extractfile(member)
        if fh is None:
            raise FileNotFoundError(f"Split JSON for {dataset_name!r} not found in {src}")
        return json.loads(fh.read().decode("utf-8"))


def load_ladder_b_roster() -> pd.DataFrame:
    """Load the 44 Ladder B higher-order combinatorial landscapes."""
    return pd.read_csv(METADATA_DIR / "ladder_b_datasets.csv")


def load_ladder_b_epistasis() -> pd.DataFrame:
    """Load GraphFLA reciprocal-sign epistasis metrics for Ladder B stratification."""
    return pd.read_csv(METADATA_DIR / "ladder_b_epistasis.csv")


def load_ladder_b_families() -> dict[str, Any]:
    """Load the 31 protein-family groupings for Ladder B."""
    return json.loads((METADATA_DIR / "ladder_b_families.json").read_text(encoding="utf-8"))


def load_ladder_b_splits(dataset_name: str) -> dict[int, list[str]]:
    """Load the 10 connected-sampler single-mutation pools for one Ladder B landscape.

    Returns ``{rep_idx (0..9): [single_mut_1, ...]}``. The training set for each
    replicate is every single mutant in the pool plus every double mutant whose
    two constituents both lie in the pool; the held-out test set is every
    order >= 3 variant whose constituent singles all lie in the pool.
    """
    path = SPLITS_DIR / "ladder_b" / f"{dataset_name}.csv"
    df = pd.read_csv(path)
    out: dict[int, list[str]] = {}
    for row in df.itertuples(index=False):
        out[int(row.rep)] = [s for s in str(row.singles).split(",") if s]
    return out


def load_lattice_roster() -> pd.DataFrame:
    """Load metadata for all 15 combinatorially complete Lattice landscapes."""
    return pd.read_csv(METADATA_DIR / "lattice_datasets.csv")


def lattice_family_of(dataset_name: str) -> str:
    """Map a Lattice landscape name (e.g. ``TrpB3A``) to its protein family."""
    clean = dataset_name.removeprefix("SSMuLA__")
    if clean.startswith("TrpB"):
        return "TrpB"
    return clean


def load_lattice_init(dataset_name: str) -> pd.DataFrame:
    """Load the frozen random initial variant ordering for all 10 Lattice campaigns."""
    clean = dataset_name.removeprefix("SSMuLA__")
    path = SPLITS_DIR / "lattice" / f"{clean}_init.csv"
    return pd.read_csv(path)
