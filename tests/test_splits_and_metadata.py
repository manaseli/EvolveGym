"""Integrity tests for bundled EvolveGym rosters, metadata, and fixed splits."""

import tarfile
import unittest

import pandas as pd

from evolvegym.paths import SPLITS_DIR, results_dir
from evolvegym.splits import (
    lattice_family_of,
    load_ladder_a_roster,
    load_ladder_a_splits,
    load_ladder_b_epistasis,
    load_ladder_b_families,
    load_ladder_b_roster,
    load_ladder_b_splits,
    load_lattice_init,
    load_lattice_roster,
)


class SplitsAndMetadataTests(unittest.TestCase):
    def test_ladder_a_roster_composition(self):
        df = load_ladder_a_roster()
        self.assertEqual(len(df), 487)
        self.assertTrue(df["dataset_name"].is_unique)
        self.assertTrue((df["coverage_pct"] <= 100.0).all())
        counts = df["category"].value_counts().to_dict()
        self.assertEqual(
            counts,
            {
                "Stability": 391,
                "OrganismalFitness": 50,
                "Activity": 17,
                "Binding": 10,
                "Expression": 10,
                "Abundance": 9,
            },
        )

    def test_ladder_a_splits_archive_and_nestedness(self):
        df = load_ladder_a_roster()
        roster = set(df["dataset_name"])
        archive = SPLITS_DIR / "ladder_a_splits.tar.gz"
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".json")]
            names = {m.name.removeprefix("ladder_a/").removesuffix(".json") for m in members}
            # Verify normalized tar headers
            self.assertTrue(all(m.uname == "" and m.uid == 0 for m in members))
        self.assertEqual(names, roster)

        # Spot-check nestedness n16 ⊂ n80 ⊂ n96 ⊂ n480 on first and last assays
        for ds in [df["dataset_name"].iloc[0], df["dataset_name"].iloc[-1]]:
            sp = load_ladder_a_splits(ds)
            self.assertEqual(sp["n_seeds"], 10)
            s0 = sp["splits"]["seed_0"]
            self.assertEqual(len(s0["n16"]), 16)
            self.assertEqual(len(s0["n80"]), 80)
            self.assertEqual(s0["n80"][:16], s0["n16"])
            self.assertEqual(s0["n96"][:80], s0["n80"])
            self.assertEqual(s0["n480"][:96], s0["n96"])

    def test_ladder_b_roster_splits_and_families(self):
        df = load_ladder_b_roster()
        self.assertEqual(len(df), 44)
        self.assertTrue(df["dataset"].is_unique)
        self.assertEqual(df["family"].nunique(), 31)
        self.assertEqual(df["regime"].value_counts().to_dict(), {"additive": 22, "epistatic": 22})

        epi = load_ladder_b_epistasis()
        self.assertEqual(len(epi), 44)
        self.assertEqual(epi["regime"].value_counts().to_dict(), {"additive": 22, "epistatic": 22})

        fams = load_ladder_b_families()
        self.assertEqual(len(fams["dataset_to_family"]), 44)
        self.assertEqual(len(fams["family_groups"]["all"]), 31)
        self.assertNotIn("?", fams["family_groups"]["all"])

        per_ds = pd.read_csv(results_dir() / "nomination_sensitivity_per_dataset.csv")
        lb_fams = per_ds.loc[per_ds["task"] == "Ladder B", "family"].nunique()
        self.assertEqual(lb_fams, 31)

        for ds in df["dataset"]:
            sp = load_ladder_b_splits(ds)
            self.assertEqual(len(sp), 10)
            for rep in range(10):
                self.assertGreater(len(sp[rep]), 0)

    def test_lattice_roster_families_and_inits(self):
        df = load_lattice_roster()
        self.assertEqual(len(df), 15)
        self.assertEqual(int((df["K_positions"] == 3).sum()), 12)
        self.assertEqual(int((df["K_positions"] == 4).sum()), 3)
        families = {lattice_family_of(n) for n in df["dataset"]}
        self.assertEqual(families, {"DHFR", "GB1", "ParD2", "ParD3", "TEV", "TrpB"})

        for name in df["dataset"]:
            init_df = load_lattice_init(name)
            self.assertEqual(sorted(init_df["rep"].unique().tolist()), list(range(1, 11)))
            self.assertEqual(len(init_df), 3840)


if __name__ == "__main__":
    unittest.main()
