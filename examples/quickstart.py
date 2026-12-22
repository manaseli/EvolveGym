#!/usr/bin/env python3
"""Self-contained CPU quickstart demonstrating the EvolveGym Python API.

Runs directly on the metadata, fixed splits, and precomputed summary tables
bundled in this repository — no external downloads or GPUs required:
  1. Loads the benchmark rosters and sample fixed replicate splits for Ladder A,
     Ladder B, and Lattice.
  2. Scores a synthetic ranking on a simulated 500-variant single-substitution
     assay using ``evaluate_ranking`` and ``evaluate_sweep``.
  3. Computes a 95% bootstrap confidence interval across all 487 Ladder A assays
     and verifies exact mean agreement against ``results/nomination_sensitivity_summary.csv``.

Usage:
    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from evolvegym import (
    bootstrap_ci,
    evaluate_ranking,
    evaluate_sweep,
    load_ladder_a_roster,
    load_ladder_a_splits,
    load_ladder_b_roster,
    load_ladder_b_splits,
    load_lattice_init,
    load_lattice_roster,
)
from evolvegym.paths import results_dir


def main() -> int:
    # 1. Inspect bundled rosters and sample fixed splits
    roster_a = load_ladder_a_roster()
    roster_b = load_ladder_b_roster()
    roster_l = load_lattice_roster()
    print(
        f"Loaded rosters: Ladder A = {len(roster_a)} assays, "
        f"Ladder B = {len(roster_b)} landscapes, "
        f"Lattice = {len(roster_l)} landscapes"
    )

    ds_a = str(roster_a["dataset_name"].iloc[0])
    splits_a = load_ladder_a_splits(ds_a)
    s0 = splits_a["splits"]["seed_0"]
    assert set(s0["n16"]) <= set(s0["n80"]) <= set(s0["n96"]) <= set(s0["n480"])
    print(
        f"  Ladder A sample ({ds_a}): nested seed_0 sizes "
        f"n16={len(s0['n16'])}, n80={len(s0['n80'])}, "
        f"n96={len(s0['n96'])}, n480={len(s0['n480'])}"
    )

    ds_b = str(roster_b["dataset"].iloc[0])
    splits_b = load_ladder_b_splits(ds_b)
    print(f"  Ladder B sample ({ds_b}): {len(splits_b)} fixed replicate pools")

    ds_l = str(roster_l["dataset"].iloc[0])
    init_l = load_lattice_init(ds_l)
    print(f"  Lattice sample ({ds_l}): {init_l['rep'].nunique()} frozen initial batches")

    # 2. Score a synthetic ranking on a simulated 500-variant Ladder A assay
    rng = np.random.default_rng(42)
    amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
    variants = [f"A{pos}{aa}" for pos in range(1, 28) for aa in amino_acids if aa != "A"][:500]
    activity = rng.normal(loc=0.0, scale=1.0, size=len(variants))
    activity_scaled = (activity - activity.min()) / (activity.max() - activity.min())
    labels_df = pd.DataFrame({
        "variant": variants,
        "activity": activity,
        "activity_scaled": activity_scaled,
    })

    pred_scores = activity + rng.normal(loc=0.0, scale=0.6, size=len(variants))
    ranked = [variants[i] for i in np.argsort(-pred_scores)]

    m16 = evaluate_ranking(ranked, labels_df, k=16, task="ladder_a")
    print(
        f"\nSynthetic Ladder A evaluation (k=16): "
        f"P@16 top-10%={m16['P10']:.1f}%, top-5%={m16['P5']:.1f}%, "
        f"top-1%={m16['P1']:.1f}%, Recall@16={m16['Recall']:.1f}%, "
        f"FoundTop1={m16['FoundTop1']:.0f}%, UniqPos={m16['UniqPos']}"
    )

    sweep = evaluate_sweep(ranked, labels_df, ks=(4, 8, 16), task="ladder_a")
    print("Nomination-size sweep (k=4, 8, 16) P@k top-5%:", [round(r["P5"], 1) for r in sweep])

    # 3. Compute and verify 95% bootstrap CI against bundled summary table
    rdir = results_dir()
    per_ds = pd.read_csv(rdir / "nomination_sensitivity_per_dataset.csv")
    summary = pd.read_csv(rdir / "nomination_sensitivity_summary.csv")
    method = "EvolveRank (SaProt-1.3B)"
    la_active = per_ds[
        (per_ds["task"] == "Ladder A")
        & (per_ds["budget"] == 80)
        & (per_ds["k"] == 16)
        & (per_ds["method"] == method)
    ]
    ref = summary[
        (summary["task"] == "Ladder A")
        & (summary["budget"] == 80)
        & (summary["k"] == 16)
        & (summary["group"] == "all")
        & (summary["method"] == method)
    ].iloc[0]
    mean, lo, hi = bootstrap_ci(la_active["P5"].to_numpy(), n_resamples=1000, seed=42)
    assert abs(mean - float(ref["P5"])) < 1e-9
    assert abs(lo - float(ref["P5_lo"])) <= 0.5 and abs(hi - float(ref["P5_hi"])) <= 0.5
    print(
        f"\nVerified Ladder A n=80 {method} across {len(la_active)} assays: "
        f"P@16 top-5% = {mean:.1f}% [{lo:.1f}%, {hi:.1f}%]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
