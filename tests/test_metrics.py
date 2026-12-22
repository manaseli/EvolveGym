"""Tests for evolvegym.metrics and minimum_rank_ensemble."""

import unittest

import numpy as np
import pandas as pd

from evolvegym.metrics import (
    evaluate_ranking,
    evaluate_sweep,
    minimum_rank_ensemble,
    precision_at_k,
)


class MetricsTests(unittest.TestCase):
    def _make_ladder_a_labels(self, n: int = 100) -> pd.DataFrame:
        # 100 single-point variants across 25 positions (4 substitutions per pos)
        aas = ["A", "C", "D", "E"]
        variants = [f"M{(i // 4) + 1}{aas[i % 4]}" for i in range(n)]
        activities = np.linspace(0.0, 1.0, n)
        return pd.DataFrame(
            {
                "variant": variants,
                "activity": activities,
                "activity_scaled": activities,
            }
        )

    def test_perfect_ranking_ladder_a(self):
        df = self._make_ladder_a_labels(100)
        perfect = df.sort_values("activity", ascending=False)["variant"].tolist()
        res = evaluate_ranking(perfect, df, k=16, task="ladder_a")
        # Top 10% of 100 is top 10 variants -> 10/16 = 62.5%
        self.assertAlmostEqual(res["P10"], 10 / 16 * 100, places=6)
        self.assertAlmostEqual(res["P5"], 5 / 16 * 100, places=6)
        self.assertAlmostEqual(res["P1"], 1 / 16 * 100, places=6)
        self.assertAlmostEqual(res["Recall"], 100.0, places=6)
        self.assertAlmostEqual(res["FoundTop1"], 100.0, places=6)
        # Top 10 variants occupy positions 25 (4), 24 (4), 23 (2) -> 3 distinct positions
        self.assertEqual(res["UniqPos"], 3)

    def test_worst_ranking_scores_zero(self):
        df = self._make_ladder_a_labels(100)
        worst = df.sort_values("activity", ascending=True)["variant"].tolist()
        res = evaluate_ranking(worst, df, k=16, task="ladder_a")
        self.assertEqual(res["P10"], 0.0)
        self.assertEqual(res["P5"], 0.0)
        self.assertEqual(res["P1"], 0.0)
        self.assertEqual(res["Recall"], 0.0)
        self.assertEqual(res["FoundTop1"], 0.0)
        self.assertEqual(res["UniqPos"], 0)

    def test_evaluate_sweep_lattice_normalizes_separators(self):
        variants = [f"A1C:D2E:F3{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"]
        df = pd.DataFrame({"variant": variants, "fitness": np.arange(len(variants), dtype=float)})
        # Underscore-separated predictions + WT entry should be normalized cleanly
        preds = ["WT"] + [v.replace(":", "_") for v in reversed(variants)]
        rows = evaluate_sweep(preds, df, ks=(4, 8, 16), task="lattice")
        self.assertEqual([r["k"] for r in rows], [4, 8, 16])
        for row in rows:
            self.assertNotIn("UniqPos", row)
            self.assertEqual(row["Recall"], 100.0)
            self.assertEqual(row["FoundTop1"], 100.0)

    def test_ladder_a_found_top1_near_max_convention(self):
        df = pd.DataFrame(
            {
                "variant": [f"A{i}G" for i in range(1, 21)],
                "activity": np.linspace(0.0, 1.0, 20),
                "activity_scaled": np.linspace(0.0, 1.0, 20),
            }
        )
        # Set second-best variant to 0.99995 (above 0.9999 threshold, below exact 1.0)
        df.loc[18, "activity_scaled"] = 0.99995
        df.loc[18, "activity"] = 0.99995
        # Nominate index 18 (not 19) among top 4
        preds = ["A19G", "A1G", "A2G", "A3G"]
        res_a = evaluate_ranking(preds, df, k=4, task="ladder_a")
        res_b = evaluate_ranking(preds, df, k=4, task="ladder_b")
        self.assertEqual(res_a["FoundTop1"], 100.0)
        self.assertEqual(res_b["FoundTop1"], 0.0)

    def test_minimum_rank_ensemble(self):
        ra = ["v1", "v2", "v3", "v4"]
        rb = ["v4", "v3", "v2", "v1"]
        merged = minimum_rank_ensemble(ra, rb)
        # v1 (min=1, sum=5) and v4 (min=1, sum=5) come before v2 and v3 (min=2, sum=5)
        self.assertEqual(set(merged[:2]), {"v1", "v4"})
        self.assertEqual(set(merged[2:]), {"v2", "v3"})
        with self.assertRaises(ValueError):
            minimum_rank_ensemble(["v1", "v2"], ["v1", "v3"])
        with self.assertRaises(ValueError):
            minimum_rank_ensemble(["v1", "v1", "v2"], ["v1", "v2"])

    def test_precision_at_k_direct(self):
        pool = np.arange(100, dtype=float)
        self.assertAlmostEqual(precision_at_k(np.array([95.0, 99.0, 10.0, 20.0]), pool, 90), 50.0)

    def test_validation_rejects_duplicates_and_missing(self):
        df = self._make_ladder_a_labels(20)
        with self.assertRaises(ValueError):
            evaluate_ranking(["M1A", "M1A", "M1C", "M1D"], df, k=4, task="ladder_a")
        with self.assertRaises(ValueError):
            evaluate_ranking(["UNKNOWN", "M1A", "M1C", "M1D"], df, k=4, task="ladder_a")


if __name__ == "__main__":
    unittest.main()
