# TREAD replication package — MSR 2027

**Paper:** Beyond Source Similarity: Diagnosing Evidence Adequacy for Defect Prediction.

**Method:** TREAD (Target-Relative Evidence Adequacy Diagnosis).

## What is included

* `Full Dataset-MSR/`: 19 projects from AEEEM (61 metrics),
  JIRA (65 metrics), and PROMISE (20 metrics).
* `code/`: original and updated one-click implementations.
* `results/archived_experiment/`: manuscript-reported results
  and experimental records (19 AEEEM metrics).
* `results/updated_aeeem61_run/`: full experimental outputs
  using the 61-metric AEEEM configuration.
* `results/run_comparison/`: comparison of both experiments.
* `figures/published/`: seven manuscript result panels.
* `figures/framework/`: TREAD framework.
* `docs/`: methodology, dataset provenance, and
  artifact-to-manuscript mapping.
* `environment/`: software dependencies.
* `scripts/`: numerical verification and figure regeneration.

## Verify manuscript results

From the directory containing this README:

```bash
python -m pip install -r environment/requirements-recorded.txt
python scripts/check_manuscript_values.py
python scripts/regenerate_figures.py
```

These scripts verify manuscript statistics and regenerate
the seven result panels from the archived experimental outputs.

## Full experiment

The benchmark datasets are included in `Full Dataset-MSR/`.

```bash
python code/TREAD_MSR_AEEEM61_ONE_CLICK.py \
  --data-root "Full Dataset-MSR" \
  --output rerun_results \
  --mode full --seeds 10
```

The implementation covers within-family LOPO, source-fitted
preprocessing, class-specific GMM selection, transfer difficulty,
local ambiguity, target affinity, proximity exceedance,
downstream evaluation, ablations, and sensitivity analyses.
