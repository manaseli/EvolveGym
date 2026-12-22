#!/usr/bin/env python3
"""Generate nested fixed replicate splits (n16 ⊂ n80 ⊂ n96 ⊂ n480) for Ladder A.

For each assay and replicate ``sim`` in ``1..n_seeds``:

    all_variants = sorted(labels["variant"].astype(str))
    draw = np.random.RandomState(sim).choice(len(all_variants), size=min(480, N), replace=False)

Taking prefixes of length 16, 80, 96, and 480 guarantees strict nestedness
(``n16 ⊂ n80 ⊂ n96 ⊂ n480``) and matches the initial random batch drawn by
active-learning methods under the same replicate seed.

Usage:
    python scripts/generate_ladder_a_splits.py --labels-dir /path/to/labels --out-dir splits_out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evolvegym.splits import load_ladder_a_roster


def generate_splits_for_assay(
    dataset_name: str,
    variants: list[str],
    n_seeds: int = 10,
    budgets: tuple[int, ...] = (16, 80, 96, 480),
) -> dict:
    ordered_pool = sorted(str(v) for v in variants)
    n_total = len(ordered_pool)
    max_budget = max(budgets)
    if n_total < min(budgets):
        raise ValueError(f"{dataset_name}: only {n_total} variants (< min budget {min(budgets)})")

    splits = {}
    for seed_idx in range(n_seeds):
        sim = seed_idx + 1
        draw_size = min(max_budget, n_total)
        rng = np.random.RandomState(sim)
        draw = rng.choice(n_total, size=draw_size, replace=False)
        selected = [ordered_pool[i] for i in draw]
        entry = {"ep_simulation_num": sim}
        for b in budgets:
            entry[f"n{b}"] = selected[:b]
        splits[f"seed_{seed_idx}"] = entry

    return {
        "dataset_name": dataset_name,
        "n_variants_total": n_total,
        "n_seeds": n_seeds,
        **{f"n{b}_size": b for b in budgets},
        "seeding": (
            "np.random.RandomState(sim).choice(N, min(480, N), replace=False) over "
            "alphabetically-sorted variants; sim in 1..10; nested prefixes give n16, n80, n96, n480"
        ),
        "splits": splits,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Ladder A nested splits from label CSVs.")
    ap.add_argument("--labels-dir", type=Path, required=True, help="Directory holding {dataset}_labels.csv")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for split JSONs")
    ap.add_argument("--dataset", type=str, default=None, help="Optional single dataset name")
    ap.add_argument("--n-seeds", type=int, default=10, help="Number of replicate seeds (default: 10)")
    args = ap.parse_args()

    roster = load_ladder_a_roster()
    if args.dataset:
        roster = roster[roster["dataset_name"] == args.dataset]
        if roster.empty:
            raise SystemExit(f"Dataset {args.dataset!r} not found in Ladder A roster")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written, skipped = 0, 0
    for ds in roster["dataset_name"]:
        lab_path = args.labels_dir / f"{ds}_labels.csv"
        if not lab_path.exists():
            print(f"SKIP {ds}: missing {lab_path}")
            skipped += 1
            continue
        variants = pd.read_csv(lab_path, usecols=["variant"])["variant"].astype(str).tolist()
        payload = generate_splits_for_assay(ds, variants, n_seeds=args.n_seeds)
        (args.out_dir / f"{ds}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written += 1

    print(f"Done: {written} split JSONs written to {args.out_dir}, {skipped} skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
