# EvolveGym Data Schemas & Provenance

This repository bundles everything needed to inspect the benchmark rosters, load the exact fixed splits, score new methods, and reproduce the manuscript tables and Figure E.1 directly:

- `metadata/` — Dataset rosters, categories, wild-type sequences, provenance (`source` / `source_id`), GraphFLA epistasis values, and 44 → 31 protein-family groupings.
- `splits/` — Exact fixed replicate splits (`ladder_a_splits.tar.gz`, `ladder_b/{dataset}.csv`, `lattice/{dataset}_init.csv`).
- `results/` — Verified precomputed per-dataset and aggregate benchmark tables, 95% bootstrap CIs, and statistical tests.
- `figures/` — Publication vector PDFs (`figure1_benchmark_scheme.pdf`, `figure2_evolverank.pdf`, `figureE1_precision_by_property.pdf`).

Large binary/tabular artifacts (ground-truth DMS label CSVs, frozen PLM embeddings, MSAs, PDB structures, and raw per-run predictions) exceed GitHub's storage limits and are not stored here. Underlying DMS assays originate from their cited public deposits listed below.

---

## Label & Split File Schemas

### Ladder A Labels (`{dataset_name}_labels.csv`, external)
- `variant`: single-substitution identifier (e.g. `A123G`, 1-indexed)
- `mutated_sequence`: full amino-acid sequence of the variant
- `activity`: directionality-corrected experimental score (higher is better)
- `activity_scaled`: min-max normalized activity in `[0, 1]`
- `activity_binary`: binary functional indicator (when available)

### Ladder A Metadata (`metadata/ladder_a_datasets.csv`)
Contains all 487 curated single-substitution assays (391 Stability, 50 OrganismalFitness, 17 Activity, 10 Binding, 10 Expression, 9 Abundance). `n_single_mutants` and `coverage_pct` reflect the filtered non-synonymous standard-amino-acid single-mutant pools (`coverage_pct <= 100%`), matching `n_variants_total` in `splits/ladder_a_splits.tar.gz`. The `supervised_benchmark` flag marks the 326-assay subset originally carrying external binarization metadata; all 487 assays are evaluated across the paper's zero-shot, supervised, and active-learning benchmarks.

### Ladder A Splits (`splits/ladder_a_splits.tar.gz`)
Contains 487 JSON files (`ladder_a/{dataset_name}.json`), each with `splits.seed_0` … `splits.seed_9` corresponding to replicate `ep_simulation_num = 1..10`. Splits are strictly nested (`n16 ⊂ n80 ⊂ n96 ⊂ n480`) and can be regenerated from external label CSVs using `scripts/generate_ladder_a_splits.py`.

### Ladder B Metadata & Splits (`metadata/ladder_b_*`, `splits/ladder_b/{dataset}.csv`)
- `metadata/ladder_b_datasets.csv` maps all 44 clean landscape names to their 31 protein families (`family`), 22/22 median-split epistasis regime (`regime`), and public provenance (`source`, `source_id`).
- `metadata/ladder_b_epistasis.csv` reports GraphFLA landscape statistics (computed on GraphFLA-subsampled combinatorial neighborhoods; optional fields such as `higher_order_epistasis` or `bypass.avg_length` are empty where undefined). The `regime` column matches the manuscript's 22 additive / 22 epistatic median split (`epistasis.reciprocal_sign >= 0.195107`).
- `splits/ladder_b/{dataset}.csv` has columns `rep` (`0..9`) and `singles` (comma-separated pool of single mutations). For each replicate:
  - **Train set**: all measured single mutants in `singles` + all measured double mutants whose two constituent single mutations both lie in `singles`.
  - **Test set**: all measured variants of mutational order $\ge 3$ whose constituent single mutations all lie in `singles` (disjoint from training; $\ge 100$ test variants per split).
  - Connected-sampler splits can be generated for new landscapes with `scripts/generate_ladder_b_splits.py`.

### Lattice Initial Orders (`splits/lattice/{dataset}_init.csv`)
Columns: `rep` (`1..10`), `order_idx` (`0..383`), `variant_id`. The first 16 entries (`order_idx = 0..15`) define the shared frozen initial batch for each 80-measurement closed-loop campaign; `order_idx = 0..95` defines the initial batch for 480-measurement campaigns.

---

## Bundled Results (`results/`)

- `nomination_sensitivity_{summary,per_dataset,method_ranks,ranking_stability}.csv`: full nomination-size sweep ($k \in \{4, 8, 16\}$ at primary budget; $k \in \{8, 16, 32, 64, 96\}$ at budget 480). For Ladder B, `budget` is blank because each landscape's training size is determined by its connected-sampler single+double pool.
- `precision_by_property.csv`: per-category Ladder A top-5% Precision@16 used to render Figure E.1 (`MULTI-evolve` covers 481/487 assays: 8/9 Abundance and 386/391 Stability).
- `ssmula_external_comparison.csv`: external evaluation under the original 12-landscape SSMuLA protocol (which includes `T7` alongside 11 landscapes from the Lattice roster).
- `component_ablation_means.csv`, `controlled_ranking_holm45.csv`, `kermut_table_cells.csv`, `ladder_a_fixed_data_cells.csv`, `lattice_family6_mlde_alde.csv`, and `tableE1_wilcoxon_tests.csv`: verified manuscript tables and statistical test outputs.

---

## Data Sources & Attribution

All measurements are assembled from previously published deep mutational scanning studies:
- **ProteinGym** (Notin et al., 2023)
- **MaveDB** (Rubin et al., 2025)
- **PhiX174 complete proteome mutagenesis** (Wei et al., 2026)
- **SSMuLA** (Li et al., 2025), **CombinGym** (Chen et al., 2026), **GraphFLA** (Huang et al., 2025), **MULTI-evolve** (Tran et al., 2026), and **CH65 antibody combinatorial library** (Phillips et al., 2023)
- **UniRef100** (Suzek et al., 2015) for de novo `jackhmmer` MSAs
