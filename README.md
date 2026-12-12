# TREAD replication package — MSR 2027

**Paper:** Beyond Source Similarity: Diagnosing Evidence Adequacy for Defect Prediction.

**Method:** TREAD (Target-Relative Evidence Adequacy Diagnosis).

## What is included

* `Full Dataset-MSR/`: 19 projects from AEEEM (61 metrics),
  JIRA (65 metrics), and PROMISE (20 metrics).
* `code/`: TREAD implementation.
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

Manuscript statistics and figures are verified against their
corresponding experimental records in `results/`.

## Full experiment

```bash
python code/TREAD_MSR.py \
  --data-root "Full Dataset-MSR" \
  --output rerun_results \
  --mode full --seeds 10
```

The implementation covers within-family LOPO, source-fitted
preprocessing, class-specific GMM selection, transfer difficulty,
local ambiguity, target affinity, proximity exceedance,
downstream evaluation, ablations, and sensitivity analyses.
