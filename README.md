# TREAD replication package — MSR 2027

**Paper:** Beyond Source Similarity: Diagnosing Evidence Adequacy for Defect Prediction.

**Method:** TREAD (Target-Relative Evidence Adequacy Diagnosis).

## What is included

* `Full Dataset-MSR/`: 19 projects from AEEEM (61 metrics),
  JIRA (65 metrics), and PROMISE (20 metrics).
* `code/`: TREAD one-click implementation.
* `results/`: RQ-wise experimental results and run metadata.
* `figures/published/`: seven manuscript result panels.
* `figures/framework/`: TREAD framework.
* `docs/`: methodology, experimental provenance, and
  artifact-to-manuscript mapping.
* `environment/`: software dependencies.
* `scripts/`: numerical verification and figure regeneration.

## Verify manuscript results

```bash
python -m pip install -r environment/requirements-recorded.txt
python scripts/check_manuscript_values.py
python scripts/regenerate_figures.py
```

These scripts verify manuscript statistics and regenerate
the seven result panels from the corresponding experimental
records.

## Full experiment

```bash
python code/TREAD_MSR_FINAL_ONE_CLICK.py \
  --data-root "Full Dataset-MSR" \
  --output rerun_results \
  --mode full --seeds 10
```

The implementation covers within-family LOPO, source-fitted
preprocessing, class-specific GMM selection, transfer difficulty,
local ambiguity, target affinity, proximity exceedance,
downstream evaluation, ablations, and sensitivity analyses.

The supplied datasets use the 61-metric AEEEM configuration.
The manuscript-reported AEEEM results correspond to the
recorded 19-metric experiment.
