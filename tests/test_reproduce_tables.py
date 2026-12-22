"""Tests for CLI commands and paper table reproduction from bundled results/."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evolvegym.cli import main as cli_main
from evolvegym.paths import REPO_ROOT, results_dir

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.reproduce_paper_tables import build_formatted_tables


class ReproduceTablesTests(unittest.TestCase):
    def test_reproduce_tables_and_headline_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            tables = build_formatted_tables(Path(tmp))
            for key in (
                "ladder_a_n80_k16",
                "ladder_a_n480_k16",
                "ladder_b_all_k16",
                "lattice_n80_k16",
                "lattice_n480_k16",
                "tableE1_wilcoxon_tests",
            ):
                self.assertIn(key, tables)
            for name in tables:
                self.assertTrue((Path(tmp) / f"{name}.csv").exists())

        rdir = results_dir()
        summary = pd.read_csv(rdir / "nomination_sensitivity_summary.csv")
        la_er = summary[
            (summary["task"] == "Ladder A")
            & (summary["budget"] == 80)
            & (summary["k"] == 16)
            & (summary["group"] == "all")
            & (summary["method"] == "EvolveRank (SaProt-1.3B)")
        ]
        self.assertEqual(len(la_er), 1)
        self.assertAlmostEqual(float(la_er.iloc[0]["P5"]), 77.5, delta=0.1)
        self.assertAlmostEqual(float(la_er.iloc[0]["FoundTop1"]), 37.0, delta=0.1)

        kermut_cells = pd.read_csv(rdir / "kermut_table_cells.csv")
        k80 = kermut_cells[
            (kermut_cells["table"].astype(str) == "2")
            & (kermut_cells["method"] == "Kermut n=80")
            & (kermut_cells["metric"] == "p5")
        ]
        self.assertEqual(len(k80), 1)
        self.assertAlmostEqual(float(k80.iloc[0]["mean"]), 40.8, delta=0.1)

    def test_cli_info_evaluate_and_reproduce(self):
        self.assertEqual(cli_main(["info"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self.assertEqual(cli_main(["reproduce-tables", "--out-dir", str(tmp_path)]), 0)
            self.assertGreaterEqual(len(list(tmp_path.glob("*.csv"))), 7)

            # End-to-end CLI evaluate test
            variants = [f"A{i}G" for i in range(1, 41)]
            act = np.linspace(0.0, 1.0, len(variants))
            lab_csv = tmp_path / "labels.csv"
            pred_csv = tmp_path / "preds.csv"
            pd.DataFrame({"variant": variants, "activity": act, "activity_scaled": act}).to_csv(lab_csv, index=False)
            pd.DataFrame({"variant": variants, "score": act}).to_csv(pred_csv, index=False)
            rc = cli_main([
                "evaluate", "--task", "ladder_a",
                "--labels", str(lab_csv),
                "--predictions", str(pred_csv),
                "--score-col", "score",
                "--ks", "4,8,16",
                "--json",
            ])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
