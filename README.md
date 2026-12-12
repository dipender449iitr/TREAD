# TREAD replication package — MSR 2027

**Paper:** Beyond Source Similarity: Diagnosing Evidence Adequacy for Defect Prediction

**Method:** TREAD (Target-Relative Evidence Adequacy Diagnosis)

TREAD characterizes the difficulty, ambiguity, and target relevance of historical source evidence for cross-project defect prediction. It reports class-specific target-weighted source hardness and a separate proximity-exceedance fraction.

## Datasets

The package includes 19 projects from three software defect prediction benchmarks.

| Benchmark | Projects | Metrics in supplied data | Observation level | Defect label |
|---|---:|---:|---|---|
| AEEEM | 5 | 61 | Software class | `class` |
| JIRA | 9 | 65 | File | `RealBug` |
| PROMISE | 5 | 20 | Software class | `bug` |
| Total | 19 | — | — | — |

AEEEM labels `clean` and `buggy` are encoded as 0 and 1, respectively. JIRA uses binary defect labels, and PROMISE modules with a positive bug count are treated as defective. The supplied metric counts describe the dataset schemas; retained predictors depend on feature alignment and source-fitted preprocessing.

Benchmark references (as cited in the manuscript):

- AEEEM: D'Ambros, M., Lanza, M., and Robbes, R. (2012). Evaluating defect prediction approaches: a benchmark and an extensive comparison. *Empirical Software Engineering*, 17, 531–577.
- JIRA: Yatish, S., Jiarpakdee, J., Thongtanunam, P., and Tantithamthavorn, C. (2019). Mining software defects: Should we consider affected releases? *ICSE*, 654–665.
- PROMISE: Menzies, T., Krishna, R., and Pryor, D. (2015). The PROMISE Repository of Empirical Software Engineering Data.

## Repository structure

| Directory | Contents |
|---|---|
| `Full Dataset-MSR/` | Benchmark project CSVs |
| `code/` | TREAD implementation |
| `results/archived_experiment/` | Saved experimental summaries and run metadata |
| `figures/framework/` | TREAD framework figure |
| `figures/published/` | Seven manuscript result panels |
| `docs/` | Methodology guide and manuscript-to-artifact mapping |
| `environment/` | Recorded software versions and dependencies |
| `scripts/` | Dataset and numerical checks, and figure regeneration |

## Experimental results

The following files are located in `results/archived_experiment/`.

| Research question | Main result files |
|---|---|
| RQ1: Source-evidence characteristics | `representation_profiles.csv`, `gmm_selection.csv`, `target_diagnoses.csv`, `controlled_construct_checks.csv` |
| RQ2: Association with target prediction difficulty | `project_rq2_analysis.csv`, `diagnostic_associations.csv`, `downstream_full_metrics.csv`, `downstream_subset_metrics.csv`, `fixed_source_summary.csv` |
| RQ3: Component contributions and sensitivity | `ablation_diagnostics.csv`, `ablation_associations.csv`, `external_diagnostic_associations.csv`, `sensitivity_results.csv`, `model_variant_sensitivity.csv` |

Dataset characteristics, feature alignment, and preprocessing information are recorded in `dataset_inventory.csv`, `family_feature_schemas.json`, `feature_alignment.csv`, `excluded_columns.csv`, `dataset_quality_audit.csv`, and `source_feature_preprocessing.csv`.

See `docs/ARTIFACT_TO_MANUSCRIPT_MAP.md` for the detailed table and figure mapping, and `results/archived_experiment/START_HERE.txt` for navigation through the result files.

## Setup

Run the following commands from the repository root. The recorded Python version is 3.12.3.

```bash
python -m pip install -r environment/requirements-recorded.txt
```

## Verify saved results and regenerate figures

```bash
python scripts/check_inputs.py
python scripts/check_manuscript_values.py
python scripts/regenerate_figures.py
```

## Run the full experiment

```bash
python code/TREAD_MSR.py \
  --data-root "Full Dataset-MSR" \
  --output rerun_results \
  --mode full --seeds 10
```

Use a new output directory for an independent run. The implementation generates experimental summaries, run metadata, and detailed per-target diagnostic and prediction files. The distributed results contain aggregate and component-level outputs.

The evaluation follows within-family leave-one-project-out transfer. Preprocessing is fitted on source data; source defect labels are used during diagnosis, while target defect labels are used only for evaluation after diagnosis. The reference configuration uses lambda = 0.5, q = 5, alpha = 0.05, epsilon = 1e-8, and ten downstream learner seeds (2027–2036).

See `docs/METHODOLOGY_REPRODUCTION_GUIDE.md` for methodological details.
