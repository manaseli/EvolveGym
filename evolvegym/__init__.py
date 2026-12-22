"""EvolveGym: A fixed-budget benchmark for ML-guided directed evolution."""

from evolvegym.metrics import (
    evaluate_ranking,
    evaluate_sweep,
    minimum_rank_ensemble,
    precision_at_k,
    recall_at_k,
    found_top1,
    uniq_pos,
)
from evolvegym.splits import (
    load_ladder_a_roster,
    load_ladder_a_splits,
    load_ladder_b_roster,
    load_ladder_b_epistasis,
    load_ladder_b_families,
    load_ladder_b_splits,
    load_lattice_roster,
    load_lattice_init,
    lattice_family_of,
)
from evolvegym.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_wilcoxon_bonferroni,
    paired_permutation_holm,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "evaluate_ranking",
    "evaluate_sweep",
    "minimum_rank_ensemble",
    "precision_at_k",
    "recall_at_k",
    "found_top1",
    "uniq_pos",
    "load_ladder_a_roster",
    "load_ladder_a_splits",
    "load_ladder_b_roster",
    "load_ladder_b_epistasis",
    "load_ladder_b_families",
    "load_ladder_b_splits",
    "load_lattice_roster",
    "load_lattice_init",
    "lattice_family_of",
    "bootstrap_ci",
    "holm_bonferroni",
    "paired_wilcoxon_bonferroni",
    "paired_permutation_holm",
]
