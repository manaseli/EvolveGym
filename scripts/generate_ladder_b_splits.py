#!/usr/bin/env python3
"""Generate connected-sampler single-mutation pools for Ladder B multi-mutant splits.

For each replicate ``rep`` in ``0..n_reps-1``, shuffles all closable order >= 3
variants (whose constituent single mutations are all measured) using
``np.random.RandomState(rep)`` and grows the single-mutation pool until at least
``min_test`` (default 100) order >= 3 variants are covered by the pool.

Usage:
    python scripts/generate_ladder_b_splits.py --labels my_landscape.csv --out splits_out/MyProtein.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_ladder_b_splits(
    labels_df: pd.DataFrame,
    n_reps: int = 10,
    min_test: int = 100,
) -> pd.DataFrame:
    """Build ``n_reps`` connected-sampler single-mutation pools from a multi-mutant label table."""
    if "variant" not in labels_df.columns:
        raise ValueError("labels_df must contain a 'variant' column")
    variants = labels_df["variant"].astype(str)
    n_mut = (
        labels_df["n_mut"].astype(int)
        if "n_mut" in labels_df.columns
        else variants.map(lambda v: 0 if v == "WT" else len(v.split(":")))
    )

    singles = set(variants[n_mut == 1])
    closable_o3 = [
        set(v.split(":"))
        for v in variants[n_mut >= 3]
        if all(tok in singles for tok in v.split(":"))
    ]
    if len(closable_o3) < min_test:
        raise ValueError(
            f"Only {len(closable_o3)} closable order >= 3 variants (< min_test={min_test})"
        )

    rows = []
    for rep in range(n_reps):
        rng = np.random.RandomState(rep)
        order = rng.permutation(len(closable_o3))
        pool: set[str] = set()
        for idx in order:
            pool |= closable_o3[idx]
            if sum(1 for c in closable_o3 if c <= pool) >= min_test:
                break
        rows.append({"rep": rep, "singles": ",".join(sorted(pool))})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Ladder B connected-sampler replicate pools.")
    ap.add_argument("--labels", type=Path, required=True, help="CSV with 'variant' (and optional 'n_mut')")
    ap.add_argument("--out", type=Path, required=True, help="Output split CSV path")
    ap.add_argument("--n-reps", type=int, default=10, help="Number of replicates (default: 10)")
    ap.add_argument("--min-test", type=int, default=100, help="Minimum held-out order >= 3 test size")
    args = ap.parse_args()

    df = pd.read_csv(args.labels)
    splits_df = generate_ladder_b_splits(df, n_reps=args.n_reps, min_test=args.min_test)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(args.out, index=False)
    print(f"Wrote {len(splits_df)} replicate pools to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
