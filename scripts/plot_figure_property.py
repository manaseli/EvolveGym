#!/usr/bin/env python3
"""Generate Figure E.1 (Precision@16 top-5% by protein property) from bundled results.

Reads ``results/precision_by_property.csv`` and ``metadata/ladder_a_datasets.csv``
directly — no external workspace or embeddings required.

Usage:
    python scripts/plot_figure_property.py [--out-dir figures_out]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from evolvegym.paths import METADATA_DIR, results_dir

DOT_PALETTE = [
    "#39B44A", "#FFCC57", "#F47933", "#005492", "#FFFFFF", "#7A7A7A",
    "#DAC1A2", "#9E1F63", "#AA7942", "#8B8B3A", "#8BBFC7", "#000000",
]
BAR_PALETTE = {"Zero-shot": "#dbe9f6", "Supervised": "#9ecae1", "Active": "#6baed6"}
REG_ORDER = ["Zero-shot", "Supervised", "Active"]
REG_OFFSET = {"Zero-shot": -0.48, "Supervised": 0.0, "Active": 0.48}
REG_MARKER = {"Zero-shot": "o", "Supervised": "s", "Active": "D"}
BARW = 0.42
XSPACE = 2.35
XSTEP = 0.055
YTOL = 1.6

ADDED_SUPERVISED = [
    "EVOLVEpro (ESM-2 650M)",
    "EvolveRank (ESM-2 650M)",
    "EvolveRank (SaProt-650M)",
]


def beeswarm(y: np.ndarray, cx: float, xstep: float = XSTEP, ytol: float = YTOL) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    xs = np.full(len(y), cx)
    placed: list[tuple[float, float]] = []
    for idx in np.argsort(y):
        yi = y[idx]
        k = 0
        while True:
            cands = [0.0] if k == 0 else [k * xstep, -k * xstep]
            done = False
            for off in cands:
                cand = cx + off
                if all(abs(cand - px) >= xstep * 0.98 or abs(yi - py) >= ytol for px, py in placed):
                    xs[idx] = cand
                    placed.append((cand, yi))
                    done = True
                    break
            if done:
                break
            k += 1
    return xs


def generate_figure(out_dir: Path) -> tuple[Path, Path]:
    df = pd.read_csv(results_dir() / "precision_by_property.csv")
    order = sorted(df["property"].unique())
    ncat = pd.read_csv(METADATA_DIR / "ladder_a_datasets.csv")["category"].value_counts().to_dict()

    method_color: dict[str, str] = {}
    reg_methods: dict[str, list[str]] = {}
    for reg in REG_ORDER:
        all_reg = sorted(df[df["regime"] == reg]["method"].unique())
        base = [m for m in all_reg if m not in ADDED_SUPERVISED]
        added = [m for m in ADDED_SUPERVISED if m in all_reg]
        reg_methods[reg] = base + added
        for j, method in enumerate(reg_methods[reg]):
            method_color[method] = DOT_PALETTE[j % len(DOT_PALETTE)]

    means = df.groupby(["property", "regime"])["p95"].mean().unstack()
    assert (means["Active"] > means["Supervised"]).all()
    assert (means["Supervised"] > means["Zero-shot"]).all()

    plt.rcParams.update({
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 15,
        "legend.fontsize": 12,
        "legend.title_fontsize": 13,
    })
    fig, ax = plt.subplots(figsize=(13, 8))

    for i, prop in enumerate(order):
        for reg in REG_ORDER:
            sub = df[(df["property"] == prop) & (df["regime"] == reg)]
            if sub.empty:
                continue
            cx = i * XSPACE + REG_OFFSET[reg]
            ax.bar(
                cx, sub["p95"].mean(), width=BARW, color=BAR_PALETTE[reg],
                edgecolor="#5193b0", linewidth=1.3, zorder=1,
            )
            xs = beeswarm(sub["p95"].to_numpy(), cx)
            ax.scatter(
                xs, sub["p95"], c=[method_color[m] for m in sub["method"]],
                marker=REG_MARKER[reg], s=95, edgecolor="black", linewidth=0.6,
                zorder=10, clip_on=False,
            )

    disp = {"OrganismalFitness": "Organismal\nfitness"}
    ax.set_xticks([i * XSPACE for i in range(len(order))])
    ax.set_xticklabels([f"{disp.get(c, c)}\n(n={ncat.get(c, 0)})" for c in order])
    ax.set_xlabel("Protein property")
    ax.set_ylabel("Precision@16, top 5% (%)")
    ax.set_ylim(0, 80)
    ax.grid(True, axis="y", linestyle="-", alpha=0.4)

    handles = []
    for reg in REG_ORDER:
        hdr = "-".join(f"$\\bf{{{p}}}$" for p in reg.split("-"))
        handles.append(Line2D([0], [0], linestyle="none", marker="none", label=hdr))
        for m in reg_methods[reg]:
            handles.append(Line2D(
                [0], [0], marker=REG_MARKER[reg], linestyle="none",
                markerfacecolor=method_color[m], markeredgecolor="black",
                markersize=12, label=m,
            ))
    handles.append(Line2D([0], [0], linestyle="none", marker="none", label="$\\bf{Bar}$ = regime mean"))
    ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
        frameon=False, handletextpad=0.5, labelspacing=0.5,
    )

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "figureE1_precision_by_property.png"
    out_pdf = out_dir / "figureE1_precision_by_property.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot Figure E.1 from bundled EvolveGym results.")
    ap.add_argument("--out-dir", type=Path, default=Path("figures_out"), help="Output directory")
    args = ap.parse_args()
    out_png, out_pdf = generate_figure(args.out_dir)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
