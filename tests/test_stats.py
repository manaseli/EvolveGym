"""Tests for evolvegym.stats."""

import unittest

import numpy as np

from evolvegym.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_permutation_holm,
    paired_wilcoxon_bonferroni,
)


class StatsTests(unittest.TestCase):
    def test_bootstrap_ci_deterministic_and_ordered(self):
        vals = np.linspace(10.0, 90.0, 50)
        m1, lo1, hi1 = bootstrap_ci(vals, n_resamples=1000, seed=42)
        m2, lo2, hi2 = bootstrap_ci(vals, n_resamples=1000, seed=42)
        self.assertEqual((m1, lo1, hi1), (m2, lo2, hi2))
        self.assertAlmostEqual(m1, 50.0, places=6)
        self.assertLess(lo1, m1)
        self.assertGreater(hi1, m1)

    def test_holm_bonferroni_monotonic(self):
        adj = holm_bonferroni([0.001, 0.04, 0.03, 0.20])
        np.testing.assert_allclose(adj, [0.004, 0.09, 0.09, 0.20], atol=1e-12)

    def test_paired_wilcoxon_and_permutation(self):
        rng = np.random.default_rng(0)
        b = rng.normal(50.0, 5.0, size=60)
        a_strong = b + 5.0
        a_null = b.copy()

        w_res = paired_wilcoxon_bonferroni([(a_strong, b), (a_null, b)])
        self.assertEqual(w_res[0]["wins"], 60)
        self.assertLess(w_res[0]["p_bonferroni"], 1e-6)
        self.assertEqual(w_res[1]["p_bonferroni"], 1.0)

        p_res = paired_permutation_holm([(a_strong, b), (a_null, b)], n_permutations=2000, seed=42)
        self.assertLess(p_res[0]["p_holm"], 0.01)
        self.assertGreater(p_res[1]["p_holm"], 0.5)

    def test_empty_or_all_nan_contrasts_raise(self):
        nans = np.array([np.nan, np.nan])
        with self.assertRaises(ValueError):
            paired_wilcoxon_bonferroni([(nans, nans)])
        with self.assertRaises(ValueError):
            paired_permutation_holm([(nans, nans)], n_permutations=100)


if __name__ == "__main__":
    unittest.main()
