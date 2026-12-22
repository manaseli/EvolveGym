"""Statistical protocol used in EvolveGym: bootstrap CIs, Wilcoxon, and permutation tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` using percentile bootstrap over aggregation units.

    Matches the manuscript protocol: 1,000 resamples, 95% CI (``alpha=0.05``), seed 42.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("values must contain at least one finite observation")
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean, lo, hi


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Compute Holm-Bonferroni step-down adjusted p-values (capped at 1.0)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def paired_wilcoxon_bonferroni(
    contrasts: Sequence[tuple[Sequence[float], Sequence[float]]],
) -> list[dict[str, float | int]]:
    """Two-sided paired Wilcoxon signed-rank tests with Bonferroni correction across ``contrasts``."""
    m = len(contrasts)
    results: list[dict[str, float | int]] = []
    for a, b in contrasts:
        x = np.asarray(a, dtype=float)
        y = np.asarray(b, dtype=float)
        if x.shape != y.shape:
            raise ValueError("Paired arrays must have identical shapes")
        diff = x - y
        diff = diff[np.isfinite(diff)]
        if diff.size == 0:
            raise ValueError("Contrast contains no finite paired observations")
        wins = int(np.sum(diff > 0))
        losses = int(np.sum(diff < 0))
        ties = int(np.sum(diff == 0))
        if np.all(diff == 0):
            stat, p_raw = 0.0, 1.0
        else:
            res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            stat, p_raw = float(res.statistic), float(res.pvalue)
        results.append(
            {
                "n": int(diff.size),
                "mean_diff": float(np.mean(diff)),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "statistic": stat,
                "p_raw": p_raw,
                "p_bonferroni": min(1.0, p_raw * m),
            }
        )
    return results


def paired_permutation_holm(
    contrasts: Sequence[tuple[Sequence[float], Sequence[float]]],
    n_permutations: int = 99999,
    seed: int = 42,
) -> list[dict[str, float | int]]:
    """Two-sided paired sign-flip permutation tests with Holm-Bonferroni correction."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    raw_p: list[float] = []
    for a, b in contrasts:
        x = np.asarray(a, dtype=float)
        y = np.asarray(b, dtype=float)
        if x.shape != y.shape:
            raise ValueError("Paired arrays must have identical shapes")
        diff = x - y
        diff = diff[np.isfinite(diff)]
        if diff.size == 0:
            raise ValueError("Contrast contains no finite paired observations")
        obs = float(abs(np.mean(diff)))
        # Compute in chunks to keep memory modest for large n_permutations
        chunk = 10000
        exceed = 0
        done = 0
        while done < n_permutations:
            cur = min(chunk, n_permutations - done)
            signs = rng.choice((-1.0, 1.0), size=(cur, diff.size))
            perm_means = np.abs((signs * diff).mean(axis=1))
            exceed += int(np.sum(perm_means >= obs - 1e-12))
            done += cur
        p_raw = float((exceed + 1) / (n_permutations + 1))
        raw_p.append(p_raw)
        rows.append(
            {
                "n": int(diff.size),
                "mean_diff": float(np.mean(diff)),
                "wins": int(np.sum(diff > 0)),
                "ties": int(np.sum(diff == 0)),
                "losses": int(np.sum(diff < 0)),
                "p_raw": p_raw,
            }
        )
    adj = holm_bonferroni(raw_p)
    for row, p_adj in zip(rows, adj):
        row["p_holm"] = float(p_adj)
    return rows
