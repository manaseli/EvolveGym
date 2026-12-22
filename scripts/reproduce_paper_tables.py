#!/usr/bin/env python3
"""Reproduce EvolveGym manuscript summary tables from bundled precomputed results.

Verifies per-dataset means (exact) and 95% bootstrap confidence intervals against
``results/nomination_sensitivity_summary.csv`` across all three tasks without
requiring external embeddings or raw model predictions.

Usage:
    python scripts/reproduce_paper_tables.py [--out-dir tables_out]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evolvegym.paths import results_dir
from evolvegym.splits import load_ladder_b_families
from evolvegym.stats import bootstrap_ci


def format_ci(mean: float, lo: float, hi: float) -> str:
    return f"{mean:.1f} [{lo:.1f}, {hi:.1f}]"


def verify_per_dataset_bootstrap(
    summary: pd.DataFrame,
    per_ds: pd.DataFrame,
) -> dict[str, float]:
    """Recompute means and 95% bootstrap CIs from per-dataset scores and verify agreement."""
    fam_info = load_ladder_b_families()
    groups_b = fam_info["dataset_groups"]
    max_mean_delta: dict[str, float] = {}

    for row in summary.itertuples(index=False):
        task, budget, method, k, group = row.task, row.budget, row.method, int(row.k), row.group
        sub = per_ds[(per_ds["task"] == task) & (per_ds["method"] == method) & (per_ds["k"] == k)]
        if pd.notna(budget):
            sub = sub[sub["budget"] == budget]
        if task == "Ladder B" and group in groups_b:
            sub = sub[sub["dataset"].isin(groups_b[group])]

        # Lattice aggregates equally across the 6 protein families (pooling the 10 TrpB landscapes).
        if task == "Lattice":
            agg = sub.groupby("family", as_index=False)[["P10", "P5", "P1", "Recall", "FoundTop1"]].mean()
            ci_tol = 1e-9
        else:
            agg = sub
            ci_tol = 0.75 if task == "Ladder A" else 1e-9

        assert len(agg) == int(row.units), (
            f"Unit count mismatch for {task}/{method}/k={k}/{group}: {len(agg)} vs {row.units}"
        )

        metrics = ["P10", "P5", "P1", "Recall", "FoundTop1"]
        if task == "Ladder A" and pd.notna(row.UniqPos):
            metrics.append("UniqPos")

        for m in metrics:
            mean, lo, hi = bootstrap_ci(agg[m].to_numpy(), n_resamples=1000, seed=42)
            ref_mean = float(getattr(row, m))
            ref_lo = float(getattr(row, f"{m}_lo"))
            ref_hi = float(getattr(row, f"{m}_hi"))
            delta = abs(mean - ref_mean)
            assert delta < 1e-9, f"Mean mismatch for {task}/{method}/{m}: {mean} vs {ref_mean}"
            assert abs(lo - ref_lo) <= ci_tol and abs(hi - ref_hi) <= ci_tol, (
                f"CI mismatch for {task}/{method}/{m}: [{lo:.2f}, {hi:.2f}] vs [{ref_lo:.2f}, {ref_hi:.2f}]"
            )
            max_mean_delta[task] = max(max_mean_delta.get(task, 0.0), delta)

    return max_mean_delta


def build_formatted_tables(out_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    rdir = results_dir()
    summary = pd.read_csv(rdir / "nomination_sensitivity_summary.csv")
    per_ds = pd.read_csv(rdir / "nomination_sensitivity_per_dataset.csv")
    fixed_t2 = pd.read_csv(rdir / "ladder_a_fixed_data_cells.csv")
    kermut_cells = pd.read_csv(rdir / "kermut_table_cells.csv")
    holm45 = pd.read_csv(rdir / "controlled_ranking_holm45.csv")
    ablations = pd.read_csv(rdir / "component_ablation_means.csv")
    mlde_alde = pd.read_csv(rdir / "lattice_family6_mlde_alde.csv")
    ssmula = pd.read_csv(rdir / "ssmula_external_comparison.csv")
    wilcoxon_e1 = pd.read_csv(rdir / "tableE1_wilcoxon_tests.csv")

    checks = verify_per_dataset_bootstrap(summary, per_ds)
    print(
        f"Verified all {len(summary)} summary rows (means + 95% bootstrap CIs) "
        f"against per-dataset scores (max |delta| = {max(checks.values()):.2e})"
    )

    tables: dict[str, pd.DataFrame] = {}

    def _fmt_panel(mask: pd.Series, include_uniqpos: bool) -> pd.DataFrame:
        sub = summary.loc[mask].copy()
        rows = []
        for r in sub.itertuples(index=False):
            row = {
                "Method": r.method,
                "N": int(r.datasets),
                "Units": int(r.units),
                "P@k top 10%": format_ci(r.P10, r.P10_lo, r.P10_hi),
                "P@k top 5%": format_ci(r.P5, r.P5_lo, r.P5_hi),
                "P@k top 1%": format_ci(r.P1, r.P1_lo, r.P1_hi),
                "Recall@k": format_ci(r.Recall, r.Recall_lo, r.Recall_hi),
                "FoundTop1": format_ci(r.FoundTop1, r.FoundTop1_lo, r.FoundTop1_hi),
            }
            if include_uniqpos and pd.notna(r.UniqPos):
                row["UniqPos"] = format_ci(r.UniqPos, r.UniqPos_lo, r.UniqPos_hi)
            rows.append(row)
        return pd.DataFrame(rows)

    tables["ladder_a_n80_k16"] = _fmt_panel(
        (summary["task"] == "Ladder A") & (summary["budget"] == 80) & (summary["k"] == 16) & (summary["group"] == "all"),
        include_uniqpos=True,
    )
    tables["ladder_a_n480_k16"] = _fmt_panel(
        (summary["task"] == "Ladder A") & (summary["budget"] == 480) & (summary["k"] == 16) & (summary["group"] == "all"),
        include_uniqpos=True,
    )
    tables["ladder_b_all_k16"] = _fmt_panel(
        (summary["task"] == "Ladder B") & (summary["k"] == 16) & (summary["group"] == "all"),
        include_uniqpos=False,
    )
    tables["ladder_b_additive_k16"] = _fmt_panel(
        (summary["task"] == "Ladder B") & (summary["k"] == 16) & (summary["group"] == "additive"),
        include_uniqpos=False,
    )
    tables["ladder_b_epistatic_k16"] = _fmt_panel(
        (summary["task"] == "Ladder B") & (summary["k"] == 16) & (summary["group"] == "epistatic"),
        include_uniqpos=False,
    )
    tables["lattice_n80_k16"] = _fmt_panel(
        (summary["task"] == "Lattice") & (summary["budget"] == 80) & (summary["k"] == 16) & (summary["group"] == "all"),
        include_uniqpos=False,
    )
    tables["lattice_n480_k16"] = _fmt_panel(
        (summary["task"] == "Lattice") & (summary["budget"] == 480) & (summary["k"] == 16) & (summary["group"] == "all"),
        include_uniqpos=False,
    )
    tables["ladder_a_fixed_data"] = fixed_t2
    tables["kermut_table_cells"] = kermut_cells
    tables["tableE1_wilcoxon_tests"] = wilcoxon_e1
    tables["controlled_ranking_holm45"] = holm45
    tables["component_ablations"] = ablations
    tables["lattice_mlde_alde"] = mlde_alde
    tables["ssmula_external"] = ssmula

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"Wrote {len(tables)} CSV tables to {out_dir}")

    return tables


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce EvolveGym manuscript tables from bundled results/")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for formatted CSVs")
    args = ap.parse_args()
    tables = build_formatted_tables(args.out_dir)
    for key in ["ladder_a_n80_k16", "ladder_b_all_k16", "lattice_n80_k16"]:
        print(f"\n=== {key} ===")
        print(tables[key].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
