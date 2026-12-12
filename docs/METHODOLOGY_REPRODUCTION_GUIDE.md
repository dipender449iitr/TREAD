# TREAD methodology and reproduction guide

This guide links the methodology in Section III of the manuscript to the implementation (`code/TREAD_MSR.py`) and the saved experimental results in `results/archived_experiment/`. Result filenames below are relative to that directory.

## Framework phases

1. **Inputs and preprocessing.** Hold out one target project within each benchmark family. Align common numeric metrics, fit median imputation, constant-feature removal, and median/IQR scaling on the source data, and apply the fitted transformation to the target metrics. See `feature_alignment.csv`, `excluded_columns.csv`, and `source_feature_preprocessing.csv`.
2. **Within-class representation discovery.** Fit diagonal-covariance Gaussian mixture models separately to pooled non-defective and defective source modules. Retain admissible candidates within the BIC tolerance and select the partition with the highest project-held-out stability, preferring fewer components on ties. Each assigned component must contain at least max(20, d) observations, where d is the number of retained metrics. See `gmm_selection.csv` and `representation_profiles.csv`.
3. **Source evidence hardness.** Estimate prediction difficulty (D) from the log loss of calibrated logistic regression and random forest probes evaluated on held-out source projects. Fit preprocessing, probes, and calibration without the held-out source project. Estimate local class ambiguity (A) using nearest same-class and opposite-class source observations. Combine the two measures as H = lambda D + (1 - lambda) A. See `representation_profiles.csv` and `probe_fold_diagnostics.csv`.
4. **Unlabeled target proximity and representation relevance.** Use source leave-one-out q-th nearest-neighbor distances to establish the proximity threshold. Compare target-to-source distances with that threshold to obtain the proximity-exceedance fraction U. For source-proximate target modules, compute equal-prior component responsibilities separately within each source class and average them to obtain component affinity T. See `target_diagnoses.csv`, `representation_profiles.csv`, and `responsibility_concentration.csv`.
5. **Target-relative evidence diagnosis.** Compute each component's target-weighted hardness contribution R as T multiplied by H, and sum the contributions within each source class to obtain R0 and R1. Report U separately. When no target modules pass the proximity check, target affinity and class scores are unavailable. See `representation_profiles.csv` and `target_diagnoses.csv`.

## Experimental protocol

The main evaluation uses 19 leave-one-project-out targets from AEEEM (5), JIRA (9), and PROMISE (5). Transfer takes place within each benchmark family. Source defect labels are used for representation discovery and hardness estimation. Target metrics are used for proximity and affinity; target defect labels are used only after diagnosis for evaluation.

The reference settings are lambda = 0.5, q = 5, alpha = 0.05, and epsilon = 1e-8. The primary downstream learner is gradient-boosted trees; logistic regression and random forest provide learner-sensitivity checks. Downstream classifiers evaluate all target modules, including modules outside the source-proximity threshold. The ten learner seeds (2027–2036) are averaged within each target project before project-level comparisons. See `run_manifest.json`, `downstream_full_metrics.csv`, `downstream_subset_metrics.csv`, and `project_rq2_analysis.csv`.

## Reproduction and saved outputs

From the repository root, execute the following command with a fresh output directory:

```bash
python code/TREAD_MSR.py --data-root "Full Dataset-MSR" --output rerun_results --mode full --seeds 10
```
