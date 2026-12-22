"""Canonical EvolveGym evaluation metrics and minimum-rank ensembling.

Matches the exact definitions reported in the EvolveGym manuscript:
- Precision@k (top 10%, top 5%, top 1% percentile bands of the candidate pool)
- Recall@k (fraction of the candidate pool's true top-k variants nominated)
- FoundTop1 (whether the single best variant was nominated)
- UniqPos (Ladder A: distinct mutated positions among nominations in the true top 10%)
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

_SINGLE_MUT_RE = re.compile(r"^[A-Za-z](\d+)[A-Za-z]$")


def _extract_activity(labels_df: pd.DataFrame) -> pd.DataFrame:
    df = labels_df.copy()
    if "activity" not in df.columns:
        if "fitness" in df.columns:
            df = df.rename(columns={"fitness": "activity"})
        else:
            raise ValueError("labels_df must contain an 'activity' or 'fitness' column")
    if "variant" not in df.columns:
        raise ValueError("labels_df must contain a 'variant' column")
    df["variant"] = df["variant"].astype(str)
    if not df["variant"].is_unique:
        raise ValueError("labels_df['variant'] must contain unique variant identifiers")
    if not np.isfinite(df["activity"].to_numpy(dtype=float)).all():
        raise ValueError("labels_df['activity'] must contain only finite values")
    return df


def _normalize_predictions(
    ranked_variants: Sequence[str],
    task: str,
) -> list[str]:
    preds = [str(v) for v in ranked_variants]
    if task.lower() == "lattice":
        preds = [v.replace("_", ":") for v in preds if v != "WT"]
    return preds


def precision_at_k(
    selected_values: np.ndarray,
    pool_values: np.ndarray,
    percentile: float,
) -> float:
    """Fraction (%) of selected variants at or above ``percentile`` of ``pool_values``."""
    threshold = float(np.percentile(pool_values, percentile))
    return float(np.mean(selected_values >= threshold) * 100.0)


def recall_at_k(
    selected_variants: Sequence[str],
    true_top_k: set[str],
    k: int,
) -> float:
    """Fraction (%) of the true top-k variants captured in ``selected_variants[:k]``."""
    return float(len(set(selected_variants[:k]) & true_top_k) / k * 100.0)


def found_top1(
    selected_variants: Sequence[str],
    selected_values: np.ndarray,
    labels_df: pd.DataFrame,
    task: str = "ladder_a",
) -> float:
    """Return 100.0 if the best variant is nominated, else 0.0.

    Matches the manuscript's documented task conventions:
    - Ladder A: ``activity_scaled >= 0.9999`` when ``activity_scaled`` is present
      (otherwise exact maximum ``activity``).
    - Ladder B and Lattice: exact maximum ``activity``.
    """
    task_norm = task.lower().replace(" ", "_")
    if task_norm == "ladder_a" and "activity_scaled" in labels_df.columns:
        best = set(labels_df.loc[labels_df["activity_scaled"] >= 0.9999, "variant"].astype(str))
        return 100.0 if (set(selected_variants) & best) else 0.0
    max_val = float(labels_df["activity"].max())
    return 100.0 if bool(np.any(selected_values == max_val)) else 0.0


def uniq_pos(
    selected_variants: Sequence[str],
    selected_values: np.ndarray,
    top10_threshold: float,
) -> int:
    """Number of distinct mutated positions among nominations in the true top 10% (Ladder A)."""
    positions: set[int] = set()
    for variant, val in zip(selected_variants, selected_values):
        if val < top10_threshold or variant == "WT":
            continue
        match = _SINGLE_MUT_RE.fullmatch(str(variant))
        if match is None:
            raise ValueError(f"Expected single-substitution code like A123G, got {variant!r}")
        positions.add(int(match.group(1)))
    return len(positions)


def evaluate_sweep(
    ranked_variants: Sequence[str],
    labels_df: pd.DataFrame,
    ks: Iterable[int] = (16,),
    task: str = "ladder_a",
) -> list[dict[str, float | int]]:
    """Evaluate a ranked candidate list across one or more nomination sizes ``ks``.

    Parameters
    ----------
    ranked_variants : sequence of str
        Candidate variants ordered from best (rank 1) to worst. Must contain at
        least ``max(ks)`` unique variants present in ``labels_df['variant']``.
    labels_df : pd.DataFrame
        Candidate pool ground truth with columns ``variant`` and ``activity``
        (or ``fitness``), plus optional ``activity_scaled`` for Ladder A.
    ks : iterable of int
        Nomination sizes to evaluate (e.g. ``(16,)`` or ``(4, 8, 16)``).
    task : {'ladder_a', 'ladder_b', 'lattice'}
        Benchmark task name controlling UniqPos and FoundTop1 tie convention.
    """
    ks_list = [int(k) for k in ks]
    if not ks_list or min(ks_list) <= 0:
        raise ValueError("ks must be a non-empty sequence of positive integers")

    task_norm = task.lower().replace(" ", "_")
    if task_norm not in {"ladder_a", "ladder_b", "lattice"}:
        raise ValueError(f"Unknown task {task!r}; expected ladder_a, ladder_b, or lattice")

    df = _extract_activity(labels_df)
    preds = _normalize_predictions(ranked_variants, task_norm)
    max_k = max(ks_list)
    if len(preds) < max_k:
        raise ValueError(f"Need at least {max_k} ranked variants, received {len(preds)}")
    top_max = preds[:max_k]
    if len(set(top_max)) != max_k:
        raise ValueError("ranked_variants contains duplicate variant IDs within top max(ks)")

    activity_by_var = df.set_index("variant")["activity"].astype(float)
    missing = set(top_max) - set(activity_by_var.index)
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(f"Nominated variants missing from labels_df: {sample}")

    pool_vals = df["activity"].to_numpy(dtype=float)
    q90, q95, q99 = [float(x) for x in np.percentile(pool_vals, [90, 95, 99])]

    sorted_vars = df.sort_values(["activity", "variant"], ascending=[False, True])["variant"].astype(str).tolist()
    truth_by_k = {k: set(sorted_vars[:k]) for k in ks_list}
    selected_all_vals = activity_by_var.loc[top_max].to_numpy(dtype=float)

    rows: list[dict[str, float | int]] = []
    for k in ks_list:
        top_k = top_max[:k]
        vals_k = selected_all_vals[:k]
        row: dict[str, float | int] = {
            "k": k,
            "P10": float(np.mean(vals_k >= q90) * 100.0),
            "P5": float(np.mean(vals_k >= q95) * 100.0),
            "P1": float(np.mean(vals_k >= q99) * 100.0),
            "Recall": recall_at_k(top_k, truth_by_k[k], k),
            "FoundTop1": found_top1(top_k, vals_k, df, task=task_norm),
        }
        if task_norm == "ladder_a":
            row["UniqPos"] = uniq_pos(top_k, vals_k, q90)
        rows.append(row)
    return rows


def evaluate_ranking(
    ranked_variants: Sequence[str],
    labels_df: pd.DataFrame,
    k: int = 16,
    task: str = "ladder_a",
) -> dict[str, float | int]:
    """Evaluate a ranked list at a single nomination size ``k`` (default 16)."""
    return evaluate_sweep(ranked_variants, labels_df, ks=(k,), task=task)[0]


def minimum_rank_ensemble(
    ranking_a: Sequence[str],
    ranking_b: Sequence[str],
    tie_break: str = "mean",
) -> list[str]:
    """Combine two rankings over the same candidate pool by minimum rank.

    Each variant is assigned ``min(rank_a(v), rank_b(v))`` (1-indexed, lower is
    better). Ties on the minimum rank are broken by the average rank across both
    models (``tie_break='mean'``) or by ``ranking_a`` order (``tie_break='first'``).
    """
    set_a, set_b = set(ranking_a), set(ranking_b)
    if len(set_a) != len(ranking_a) or len(set_b) != len(ranking_b):
        raise ValueError("Rankings must not contain duplicate variant identifiers")
    if set_a != set_b:
        raise ValueError("Both rankings must cover the exact same set of candidate variants")
    pos_a: Mapping[str, int] = {v: i + 1 for i, v in enumerate(ranking_a)}
    pos_b: Mapping[str, int] = {v: i + 1 for i, v in enumerate(ranking_b)}

    def _key(v: str):
        ra, rb = pos_a[v], pos_b[v]
        if tie_break == "mean":
            return (min(ra, rb), ra + rb, ra, v)
        if tie_break == "first":
            return (min(ra, rb), ra, rb, v)
        raise ValueError(f"Unknown tie_break {tie_break!r}; expected 'mean' or 'first'")

    return sorted(set_a, key=_key)
