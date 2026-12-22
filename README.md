# EvolveGym

**A benchmark for evaluating machine-learning-guided directed evolution under practical screening budgets.**

EvolveGym evaluates top-variant recovery under realistic, low-throughput screening budgets across three tasks drawn from protein engineering practice:

| Task | Scope | Protocol | Primary Budget |
|---|---|---|---|
| **Ladder A** — Beneficial single substitutions | **487** DMS assays (391 Stability, 50 Organismal Fitness, 17 Activity, 10 Binding, 10 Expression, 9 Abundance) | Zero-shot, passive supervised ($n=16, 80$), and active learning ($16 + 4\times 16 = 80$); 10 fixed nested splits per assay | 80 measurements → top 16 nominations |
| **Ladder B** — Assembling higher-order variants | **44** higher-order combinatorial landscapes (31 protein families; split into 22 additive / 22 epistatic by GraphFLA reciprocal-sign epistasis) | Train on singles + doubles from a sampled mutation pool; rank held-out order-$\ge 3$ variants; 10 connected-sampler splits | Fixed single+double pool → top 16 nominations |
| **Lattice** — Searching a site-saturated library | **15** combinatorially near-complete landscapes across **6 protein families** (12 three-site $20^3$, 3 four-site $20^4$) | Closed-loop active learning starting from 16 frozen random variants ($16 + 4\times 16 = 80$); 10 campaigns per landscape | 80 measurements → top 16 nominations |

The companion pairwise ranking method **EvolveRank** lives in its standalone repository: [github.com/manaseli/EvolveRank](https://github.com/manaseli/EvolveRank).

---

## Metrics

Every method outputs a ranked list of candidate variants, from which the top $k$ nominations ($k=16$ primary; $k \in \{4, 8, 16\}$ and $k \in \{8, 16, 32, 64, 96\}$ at budget $n=480$ in the nomination-sensitivity sweep) are scored:

- **Precision@$k$ (top 10%, top 5%, top 1%)** — percentage of the $k$ nominations landing in the true top 10% / 5% / 1% of the candidate pool.
- **Recall@$k$** — percentage of the candidate pool's true top-$k$ variants captured among the $k$ nominations.
- **FoundTop1** — percentage of runs nominating the single best variant.
- **UniqPos** *(Ladder A only)* — number of distinct mutated positions among nominations that fall in the true top 10%.

Aggregate values are averaged across datasets (Ladder A: 487 assays; Ladder B: 44 landscapes or 31 families) or protein families (Lattice: 6 families) with **95% bootstrap confidence intervals** (1,000 resamples, seed 42).

---

## Install

```bash
pip install -e .
```

Requires Python $\ge 3.9$, `numpy`, `pandas`, and `scipy` (add `pip install -e ".[plotting,dev]"` for `matplotlib` and `pytest`).

For pinned reference package versions (requires Python 3.11 or 3.12):

```bash
pip install -r requirements-repro.txt && pip install -e .
# or via conda:
conda env create -f environment.yml && conda activate evolvegym
```

---

## Quickstart

Run the self-contained CPU demo (loads bundled rosters and sample splits, scores a synthetic ranking, and verifies a 95% bootstrap CI against `results/`):

```bash
python examples/quickstart.py
```

### 1. Inspect the bundled benchmark rosters and splits

```bash
evolvegym info
```

```python
from evolvegym import (
    load_ladder_a_roster,
    load_ladder_a_splits,
    load_ladder_b_roster,
    load_ladder_b_splits,
    load_lattice_roster,
    load_lattice_init,
)

roster_a = load_ladder_a_roster()                                  # 487 assays
splits_a = load_ladder_a_splits(roster_a["dataset_name"].iloc[0])  # n16 ⊂ n80 ⊂ n96 ⊂ n480

roster_b = load_ladder_b_roster()                                  # 44 landscapes (31 families)
splits_b = load_ladder_b_splits(roster_b["dataset"].iloc[0])       # 10 connected-sampler pools

roster_l = load_lattice_roster()                                   # 15 site-saturated landscapes
init_l   = load_lattice_init(roster_l["dataset"].iloc[0])          # 10 frozen init orders
```

### 2. Evaluate your own method's rankings

```python
import pandas as pd
from evolvegym import evaluate_ranking, evaluate_sweep

labels_df = pd.read_csv("my_assay_labels.csv")     # columns: variant, activity [, activity_scaled]
ranked_variants = ["A12G", "K45R", ...]            # ordered best -> worst

# Primary evaluation (k=16)
metrics_16 = evaluate_ranking(ranked_variants, labels_df, k=16, task="ladder_a")

# Nomination-size sensitivity sweep
sweep = evaluate_sweep(ranked_variants, labels_df, ks=(4, 8, 16), task="ladder_a")
```

Or via the command line:

```bash
evolvegym evaluate \
    --task ladder_a \
    --labels my_assay_labels.csv \
    --predictions my_predictions.csv \
    --score-col predicted_score \
    --ks 4,8,16
```

### 3. Reproduce the manuscript tables and Figure E.1

Verified summary CSVs and per-dataset scores from the manuscript are bundled in `results/`, so all reported tables and the per-property figure can be reproduced and cross-checked in seconds without downloading external embeddings:

```bash
evolvegym reproduce-tables
# Export formatted CSV tables and verify all 179 summary means & 95% bootstrap CIs:
python scripts/reproduce_paper_tables.py --out-dir tables_out
# Regenerate Figure E.1 (requires matplotlib):
python scripts/plot_figure_property.py --out-dir figures_out
```

---

## Repository Layout

```text
EvolveGym/
├── evolvegym/            # Installable Python library (metrics, stats, splits, CLI)
├── examples/
│   └── quickstart.py     # Self-contained CPU walkthrough using bundled data
├── metadata/             # Canonical rosters, dataset metadata, epistasis & family mappings
│   ├── ladder_a_datasets.csv       (487 assays)
│   ├── ladder_b_datasets.csv       (44 landscapes, 31 families, 22/22 regime split, provenance)
│   ├── ladder_b_epistasis.csv      (GraphFLA landscape ruggedness & epistasis metrics)
│   ├── ladder_b_families.json      (44->31 family mapping & 22/22 additive/epistatic groups)
│   └── lattice_datasets.csv        (15 combinatorially near-complete landscapes)
├── splits/               # Exact fixed replicate splits used in the paper
│   ├── ladder_a_splits.tar.gz      (487 × 10 nested n16/n80/n96/n480 splits)
│   ├── ladder_b/                   (44 × 10 connected-sampler single-mutant pools)
│   └── lattice/                    (15 × 10 frozen random initial batches)
├── results/              # Verified precomputed tables, bootstrap CIs, and statistical tests
├── figures/              # Publication vector PDFs
│   ├── figure1_benchmark_scheme.pdf
│   ├── figure2_evolverank.pdf
│   └── figureE1_precision_by_property.pdf
├── scripts/              # Self-contained table/figure reproduction & split-builder scripts
│   ├── reproduce_paper_tables.py
│   ├── plot_figure_property.py
│   ├── generate_ladder_a_splits.py
│   └── generate_ladder_b_splits.py
├── tests/                # Unit and integrity tests covering metrics, splits, stats, and tables
├── environment.yml       # Conda environment specification (Python 3.11)
├── requirements-repro.txt # Pinned core dependencies (Python 3.11–3.12)
├── DATA.md               # Data schemas, bundled results, and public data source attribution
└── LICENSE               # MIT License
```

---

## Tests

```bash
pip install -e ".[plotting,dev]"
python -m pytest tests/ -v
```

---

## Companion Repository

- **[EvolveRank](https://github.com/manaseli/EvolveRank)** — standalone pairwise learning-to-rank package (`evolverank` & `evolverank-simulate` CLIs, ablation axes, and full test suite).

## Citation

Citation details will be added upon publication.

## License

MIT License — see [LICENSE](LICENSE).
