"""Configurable path resolution for EvolveGym metadata, splits, results, and figures."""

from __future__ import annotations

import os
from pathlib import Path


def _resolve_repo_root() -> Path:
    env_root = os.environ.get("EVOLVEGYM_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    pkg_parent = Path(__file__).resolve().parents[1]
    if (pkg_parent / "metadata").is_dir() and (pkg_parent / "splits").is_dir():
        return pkg_parent
    cwd = Path.cwd().resolve()
    if (cwd / "metadata").is_dir() and (cwd / "splits").is_dir():
        return cwd
    return pkg_parent


REPO_ROOT = _resolve_repo_root()
METADATA_DIR = REPO_ROOT / "metadata"
SPLITS_DIR = REPO_ROOT / "splits"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"


def results_dir() -> Path:
    """Directory containing precomputed paper summary CSVs (defaults to bundled results/)."""
    env = os.environ.get("EVOLVEGYM_RESULTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return RESULTS_DIR
