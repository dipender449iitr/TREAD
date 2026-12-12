# Manuscript and experimental artifacts

**Paper:** Beyond Source Similarity: Diagnosing Evidence Adequacy for Defect Prediction

The result filenames in the table are relative to `results/archived_experiment/`. Figure and script paths are relative to the repository root.

| Manuscript element | Included artifacts |
|---|---|
| Table I: benchmark characteristics | `dataset_inventory.csv`, `family_feature_schemas.json`, `feature_alignment.csv`, `excluded_columns.csv`, `dataset_quality_audit.csv` |
| Section IV: experimental configuration | `run_manifest.json`, `analysis_manifest.json`, `validation_extensions_manifest.json` |
| Source preprocessing | `source_feature_preprocessing.csv`, `excluded_columns.csv`, `dataset_quality_audit.csv` |
| Within-class representation discovery | `gmm_selection.csv`, `representation_profiles.csv` |
| Component sizes and source-project composition | `representation_project_composition.csv`, `representation_project_validity.csv`, `representation_project_associations.csv` |
| Source prediction difficulty, local ambiguity and combined hardness | `representation_profiles.csv`, `probe_fold_diagnostics.csv` |
| Target proximity and controlled metric-space cases | `target_diagnoses.csv`, `controlled_construct_checks.csv`, `class_specific_proximity.csv` |
| Target affinity and class-specific scores | `representation_profiles.csv`, `target_diagnoses.csv`, `responsibility_concentration.csv` |
| RQ1: Table II and Figure 2 | `representation_profiles.csv`, `target_diagnoses.csv`, `gmm_selection.csv` |
| RQ1: retrospective label-change control | `evaluation_only_label_negative_control.csv` |
| RQ2: Table III and Figures 3–4 | `diagnostic_associations.csv`, `project_rq2_analysis.csv`, `primary_outcomes.csv` |
| RQ2: Table IV | `downstream_full_metrics.csv` |
| RQ2: proximity-subset loss comparison | `proximity_loss_comparison.csv`, `downstream_subset_metrics.csv` |
| RQ2: oracle affinity | `oracle_affinity_comparison.csv`, `oracle_affinity_associations.csv` |
| RQ2: fixed-source JIRA analysis | `fixed_source_summary.csv`, `fixed_source_integrity.json` |
| RQ2: learner sensitivity and prevalence contrasts | `downstream_full_metrics.csv`, `downstream_subset_metrics.csv`, `retrospective_prevalence_checks.csv` |
| RQ3: Figure 5 and component comparisons | `ablation_associations.csv`, `ablation_diagnostics.csv` |
| RQ3: Table V and external diagnostics | `external_diagnostic_associations.csv`, `predictive_uncertainty.csv`, `project_rq2_analysis.csv` |
| RQ3: Table VI and parameter sensitivity | `sensitivity_results.csv` |
| RQ3: modeling and calibration alternatives | `model_variant_associations.csv`, `model_variant_sensitivity.csv`, `downstream_calibration_sensitivity.csv` |
| RQ3: class support and project influence | `class_count_sensitivity.csv`, `leave_one_target_influence.csv` |
| RQ3: exploratory project triage | `retrospective_project_triage.csv` |
| Supplementary project-level analyses | `family_centered_associations.csv`, `family_centered_project_data.csv`, `exploratory_incremental_prediction.csv` |
| Supplementary proximity references | `class_specific_proximity.csv`, `target_diagnoses.csv` (project-held-out proximity field) |
| Rebuttal R1.5: Ant-1.7 component contribution | `representation_profiles.csv`, `target_diagnoses.csv` |

## Figures

- Figure 1: `figures/framework/TREAD-FRAMEWORK.png`
- Figure 2(a): `figures/published/fig_rq1a_multi_component_representations.png`
- Figure 2(b): `figures/published/fig_rq1b_proximity_variation.png`
- Figure 3(a): `figures/published/fig_rq2a_R0_vs_class0_loss.png`
- Figure 3(b): `figures/published/fig_rq2b_R1_vs_class1_loss.png`
- Figure 4: `figures/published/fig_rq2c_U_vs_full_target_loss.png`
- Figure 5(a): `figures/published/fig_rq3a_class0_component_comparison.png`
- Figure 5(b): `figures/published/fig_rq3b_class1_component_comparison.png`

