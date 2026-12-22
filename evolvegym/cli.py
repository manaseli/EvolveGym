"""Command-line interface for EvolveGym."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from evolvegym.metrics import evaluate_sweep
from evolvegym.paths import results_dir
from evolvegym.splits import (
    load_ladder_a_roster,
    load_ladder_b_roster,
    load_lattice_roster,
    lattice_family_of,
)


def _cmd_info(_args: argparse.Namespace) -> int:
    la = load_ladder_a_roster()
    lb = load_ladder_b_roster()
    lat = load_lattice_roster()
    lat_fams = sorted({lattice_family_of(n) for n in lat["dataset"]})
    print("EvolveGym Benchmark Summary")
    print("===========================")
    print(f"Ladder A : {len(la)} single-substitution assays")
    if "category" in la.columns:
        counts = la["category"].value_counts().to_dict()
        print("           " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    print(f"Ladder B : {len(lb)} higher-order combinatorial landscapes")
    print(f"Lattice  : {len(lat)} site-saturated landscapes across {len(lat_fams)} families ({', '.join(lat_fams)})")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    labels_df = pd.read_csv(args.labels)
    pred_df = pd.read_csv(args.predictions)
    if args.variant_col not in pred_df.columns:
        sys.exit(f"Missing column {args.variant_col!r} in {args.predictions}")
    if args.score_col:
        if args.score_col not in pred_df.columns:
            sys.exit(f"Missing score column {args.score_col!r} in {args.predictions}")
        pred_df = pred_df.sort_values(args.score_col, ascending=False, kind="mergesort")
    ranked = pred_df[args.variant_col].astype(str).tolist()
    ks = [int(x) for x in args.ks.split(",")]
    rows = evaluate_sweep(ranked, labels_df, ks=ks, task=args.task)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(pd.DataFrame(rows).to_string(index=False))
    return 0


def _cmd_reproduce_tables(args: argparse.Namespace) -> int:
    summary = pd.read_csv(results_dir() / "nomination_sensitivity_summary.csv")
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("Ladder A (n=80, k=16)", (summary["task"] == "Ladder A") & (summary["budget"] == 80) & (summary["k"] == 16) & (summary["group"] == "all"), True),
        ("Ladder A (n=480, k=16)", (summary["task"] == "Ladder A") & (summary["budget"] == 480) & (summary["k"] == 16) & (summary["group"] == "all"), True),
        ("Ladder B (all 44, k=16)", (summary["task"] == "Ladder B") & (summary["k"] == 16) & (summary["group"] == "all"), False),
        ("Ladder B (additive 22, k=16)", (summary["task"] == "Ladder B") & (summary["k"] == 16) & (summary["group"] == "additive"), False),
        ("Ladder B (epistatic 22, k=16)", (summary["task"] == "Ladder B") & (summary["k"] == 16) & (summary["group"] == "epistatic"), False),
        ("Lattice (6 families, n=80, k=16)", (summary["task"] == "Lattice") & (summary["budget"] == 80) & (summary["k"] == 16) & (summary["group"] == "all"), False),
        ("Lattice (6 families, n=480, k=16)", (summary["task"] == "Lattice") & (summary["budget"] == 480) & (summary["k"] == 16) & (summary["group"] == "all"), False),
    ]
    base_cols = ["method", "datasets", "units", "P10", "P5", "P1", "Recall", "FoundTop1"]
    for title, mask, include_uniqpos in panels:
        cols = base_cols + (["UniqPos"] if include_uniqpos else [])
        sub = summary.loc[mask, [c for c in cols if c in summary.columns]].copy()
        print(f"\n=== {title} ===")
        print(sub.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        if out_dir:
            slug = title.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("=", "")
            sub.to_csv(out_dir / f"{slug}.csv", index=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolvegym", description="EvolveGym benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show EvolveGym dataset counts and task composition")
    p_info.set_defaults(func=_cmd_info)

    p_eval = sub.add_parser("evaluate", help="Evaluate a ranked prediction CSV against ground-truth labels")
    p_eval.add_argument("--task", choices=["ladder_a", "ladder_b", "lattice"], required=True)
    p_eval.add_argument("--labels", required=True, help="CSV with 'variant' and 'activity' (or 'fitness')")
    p_eval.add_argument("--predictions", required=True, help="CSV with ranked variants (or variant + score column)")
    p_eval.add_argument("--variant-col", default="variant")
    p_eval.add_argument("--score-col", default=None, help="Optional score column (sorted descending); omit if already ranked")
    p_eval.add_argument("--ks", default="16", help="Comma-separated nomination sizes, e.g. 4,8,16")
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_rep = sub.add_parser("reproduce-tables", help="Print (and optionally export) verified paper tables from bundled results/")
    p_rep.add_argument("--out-dir", default=None, help="Optional directory to write CSV tables")
    p_rep.set_defaults(func=_cmd_reproduce_tables)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
