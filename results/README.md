# Experimental Results

This directory documents experimental result summaries and their verification status for the FER+ facial emotion recognition framework.

## Current Status

A PCA-141 per-seed metrics CSV and a selected evidence archive for the manuscript's variable-dimensional V2 Table 9 runs are included. The Table 9 archive contains per-seed result JSON, validation grids, confusion matrices, and seed-42 PCA metadata. It does not contain all prediction-level files, fitted PCA objects, classifier artifacts, or model checkpoints.

The repository's experimental source code is maintained in the `src/` directory.

## Verification Status

The following software-level checks have been completed:

- Python syntax compilation for all 23 source files.
- Path regression testing and PCA-141 audit-helper unit tests, with all 6 tests passing in GitHub Actions.
- GitHub Actions dependency installation, source compilation, and test execution completed successfully.
- Repository and dataset path configuration corrections.

These checks validate basic source-code syntax and path resolution. They do not establish successful execution of the complete experimental workflows.

## Experimental Results and Reproducibility

Complete dataset-based execution, full training reruns, and independent reproduction of previously reported experimental metrics have not yet been verified.

Accordingly, no historical experimental metrics are presented here as independently reproduced results.

Verified result summaries and evaluation reports may be added after the corresponding experiments have been executed and their outputs checked.

## Data and Artifact Policy

Large or restricted research artifacts are not maintained in this directory.

The following items should remain outside the public or version-controlled source package:

- FER+ dataset files.
- Extracted feature tensors and intermediate arrays.
- Trained model checkpoints and weights.
- Large generated experiment outputs.

## Reporting Guidelines

Any future result documentation should identify:

- Experiment name and configuration.
- Dataset split used for evaluation.
- Random seed, where applicable.
- Evaluation metrics and calculation protocol.
- Relevant source script.
- Verification status and reproducibility limitations.

**Note:** This directory contains a metrics CSV and documentation, but not the raw per-run experimental artifacts. It should not be interpreted as evidence that all reported experimental results have been independently reproduced.

## Audited PCA-141 Matched Ablation Metrics

The file [`pca141_three_seed_per_seed_metrics.csv`](pca141_three_seed_per_seed_metrics.csv) records the previously inspected local evaluation summaries for A1–A4 at the common PCA dimension of 141, across seeds 42, 123, and 2024. It includes test accuracy, test Macro-F1, test balanced accuracy, validation Macro-F1, and PCA explained variance for each seed/variant.

**Provenance and verification:** These values were transcribed from the local result summaries. A subsequent local evidence audit completed successfully for all 12 PCA-141 records (3 seeds × 4 variants). The audit confirmed agreement between the CSV, each `final_results.json`, validation-based configuration selection, test predictions, and confusion matrices. It also checked the documented safeguards and prediction-level metric consistency. The audit was run against the user's existing local result folders; raw per-run JSON files, predictions, and confusion matrices remain outside this Git repository. This is an artifact-consistency audit, not a fresh training run or an independent end-to-end reproduction from raw data.

The PCA dimension is fixed at 141 across variants; the retained explained-variance ratio is not identical across variants. The original raw-fusion baseline uses a different PCA dimension and is not part of this matched-dimensional A1–A4 table.

## Source-artifact mapping for PCA–RBF-SVM runs

Each seed-specific evaluation script writes a summary file:

- `<FER_DATA_DIR>/results/controlled_ablation_common_pca_seed42/controlled_ablation_common_pca_summary.json`
- `<FER_DATA_DIR>/results/controlled_ablation_common_pca_seed123/controlled_ablation_common_pca_summary.json`
- `<FER_DATA_DIR>/results/controlled_ablation_common_pca_seed2024/controlled_ablation_common_pca_summary.json`

For each variant and PCA dimension (64, 128, 141), the run directory is expected to contain:

- `final_results.json` — selected validation configuration and held-out test metrics.
- `best_validation_config.json` and `validation_grid.json` — validation-based model selection evidence.
- `test_predictions.csv` and `test_confusion_matrix.csv` — held-out test prediction evidence.
- `pca_transform.joblib` and `pca_features.npz` — fitted PCA transform and transformed split features.
- `best_rbf_svm.joblib` — selected fitted classifier.

These filenames are derived from the current evaluation scripts. The local PCA-141 audit verified the 12 records for the four variants at dimension 141 across the three seeds. It did not audit all 36 configurations across dimensions 64, 128, and 141, nor did it upload raw artifacts to GitHub. Preserve dimensions 64 and 128 as separate analyses; do not mix them into the PCA-141 aggregate.


## Distinction from manuscript tables

The locally audited PCA-141 CSV documents a **separate fixed-dimensional A1–A4 follow-up evaluation**: all four variants are evaluated at PCA dimension 141 across seeds 42, 123, and 2024. It must not be substituted for manuscript tables that report earlier experiments with different PCA dimensions or checkpoints.

In the current manuscript version inspected on 23 December 2026:

- The component-level ablation table reports variant-specific PCA dimensions (A1: 456, A2: 588, A3: 165, A4: 141) and a separate controlled-ablation run.
- The principal V2 three-seed table reports the A4 runs at PCA dimensions 135, 117, and 143, respectively.
- The raw-fusion baseline is a separate 8192-D concatenation reduced to 686 PCA dimensions at a 95% variance target.

These are distinct experiment protocols/checkpoint sets. The PCA-141 follow-up audit verifies its own 12 records; it does **not** independently validate the manuscript's earlier component-level table or the manuscript's variable-dimension V2 three-seed table. Do not combine their metrics or describe them as the same run. Before final manuscript/repository release, retain a clear mapping from each manuscript table to its exact source run, configuration, and saved evidence artifacts.

## Archived source evidence — seed-42 controlled ablation

### Table 8 numerical cross-check against the archived JSON

The four rows in the manuscript's component-level Table 8 were compared with `archive/controlled_ablation_seed42_summary.json`. The archived JSON agrees with the manuscript at the displayed precision:

| Variant | PCA dim. | Validation Macro-F1 (%) | Test accuracy (%) | Test Macro-F1 (%) | Balanced accuracy (%) |
|---|---:|---:|---:|---:|---:|
| A1: Projection only | 456 | 67.20 | 77.38 | 67.80 | 63.34 |
| A2: Projection + Attention | 588 | 67.24 | 77.78 | 67.64 | 62.02 |
| A3: Projection + Adaptive Gate | 165 | 65.89 | 77.66 | 67.35 | 61.58 |
| A4: Full V2 | 141 | 67.08 | 78.02 | 66.77 | 61.76 |

The JSON also records PCA fit on TRAIN ONLY and `test_used_for_selection: false` for all four variants. This is a numerical/source-summary cross-check for Table 8, not an independent rerun: the raw prediction arrays, confusion matrices, fitted PCA/SVM objects, and original model checkpoints are not included in the repository. The manuscript explicitly distinguishes the controlled-ablation A4 checkpoint from the separate Seed-42 V2 run in Table 9; keep those runs separate.


The original `controlled_ablation_summary.json` for the seed-42 component ablation is archived at [`archive/controlled_ablation_seed42_summary.json`](archive/controlled_ablation_seed42_summary.json). It contains all four A1–A4 records, their PCA dimensions, explained variance, validation-selected RBF-SVM configurations, validation Macro-F1, test metrics, and protocol flags. The recorded protocol states that PCA was fit on training data only and that the test set was not used for model selection.

This artifact supports the seed-42 component-ablation summary (manuscript Table 8). It does **not** provide the original prediction CSVs, confusion matrices, fitted PCA/SVM objects, or the independent three-seed V2 artifacts used for manuscript Table 9. Do not treat this one JSON file as a complete end-to-end reproduction package.

## Manuscript Table 9 — three-seed V2 summary cross-check

The archived experiment-history notes report the following per-seed V2 RBF-SVM test results:

| Seed | PCA dimensions | Accuracy (%) | Macro-F1 (%) | Balanced accuracy (%) |
|---:|---:|---:|---:|---:|
| 42 | 135 | 78.1431 | 66.2437 | 60.9037 |
| 123 | 117 | 76.8950 | 65.1138 | 60.7188 |
| 2024 | 143 | 77.4125 | 66.6926 | 61.5017 |

Recalculation from these three archived per-seed summaries gives mean ± sample standard deviation (percentage points): accuracy **77.48 ± 0.63**, Macro-F1 **66.02 ± 0.81**, and balanced accuracy **61.04 ± 0.41**. The manuscript reports Macro-F1 as **66.01 ± 0.81**; the 0.01-point difference is consistent with rounding or use of higher-precision source values not retained in the archived notes. The other two aggregates reproduce at the displayed precision.

**Evidence limitation:** these per-seed values are recovered from archived experiment-history notes, not from the original three seed-specific JSON files or prediction arrays. This arithmetic cross-check validates the aggregation of the transcribed values only. It does not independently verify the underlying predictions, confusion matrices, checkpoint identities, PCA transforms, or SVM artifacts. Retain the original per-seed output folders to complete that audit.


## A0 raw-fusion baseline — code and artifact mapping

The repository contains the executable source for the A0 raw-fusion baseline:

- `src/build_raw_fusion.py` — concatenates the three backbone feature sets.
- `src/fit_pca_raw_fusion.py` — fits 95%-variance PCA on TRAIN ONLY and transforms validation/test; it writes `pca_95percent.joblib`, split-level `.npz` files, and `pca_summary.json` under `<FER_DATA_DIR>/features/pca_raw_fusion/`.
- `src/run_rbf_svm_baseline.py` — evaluates the eight RBF-SVM configurations using validation Macro-F1 and then evaluates the selected configuration on the held-out test split. Its output directory is `<FER_DATA_DIR>/results/rbf_svm_baseline/`.

The SVM script is designed to save `validation_results.csv`, `best_validation_config.json`, `final_test_results.json`, `test_classification_report.txt`, `test_confusion_matrix.csv`, and `test_predictions.csv`. It refuses to overwrite a non-empty output directory. The PCA script similarly refuses to overwrite existing PCA artifacts.

**Current evidence status:** the source scripts are present in this repository, and archived experiment notes report the A0 result (8192-D → 686-D, 95.002% variance; selected `C=10`, `gamma=scale`, `class_weight=None`; test accuracy 77.90%, Macro-F1 67.08%, balanced accuracy 60.73%). However, the original local PCA/SVM output files listed above have not yet been committed or independently inspected from their source directory. Therefore, source-code availability and historical metric notes do not amount to a raw-artifact audit or a fresh rerun. Keep A0 separate from the 141-dimensional A1–A4 fixed-dimensional comparison.


### A0 audit utility

Added `src/audit_a0_evidence.py` to check the original A0 raw-fusion PCA/SVM output folder without retraining. It validates PCA metadata and split tensor dimensions, validation-grid selection, test predictions and class-name alignment, recomputed test metrics, and confusion-matrix consistency. Run it using the command in `docs/REPRODUCIBILITY_WORKFLOW.md`. The user ran the audit against the original local A0 output folder and it passed. It confirmed the 8192-to-686 PCA metadata, 0.95001978 explained variance, expected split tensor dimensions, validation-grid selection, 3,285 test predictions, recomputed test metrics (accuracy 0.778995, Macro-F1 0.670845, balanced accuracy 0.607332), and exact confusion-matrix agreement. This is an artifact-consistency audit of existing local outputs, not fresh training or independent reproduction from raw images. The raw artifacts remain outside this repository.


## Manuscript Table 9 — archived V2 source evidence

Selected source artifacts for the variable-dimensional V2 three-seed runs are archived under [`table9_v2_seeded/`](table9_v2_seeded/), with a detailed inventory and audit report in [`table9_v2_seeded/README.md`](table9_v2_seeded/README.md). The archive includes each seed's final metrics JSON, validation grid, and confusion matrix; it also includes seed-42 PCA metadata and the seed-2024 publication-metrics summary.

An audit repeated from the uploaded source files verified the validation-selected configuration, 3,285-row confusion-matrix totals, and agreement of recomputed accuracy, Macro-F1, and balanced accuracy with the saved JSON for seeds 42, 123, and 2024. For seeds 123 and 2024, the JSON-embedded confusion matrices also match their CSV files. Seed-42 PCA metadata records 135 components from 512 dimensions, 95.03257% explained variance, and TRAIN-ONLY fitting.

Using the full-precision per-seed JSON metrics, the recalculated mean ± sample SD is 77.48351091 ± 0.62707314% accuracy, 66.01669103 ± 0.81352330% Macro-F1, and 61.04137714 ± 0.40921074% balanced accuracy. Therefore, the two-decimal Macro-F1 aggregate should be **66.02 ± 0.81%**, not 66.01 ± 0.81% as currently printed in the locked 10 December 2026 manuscript. The correction is documented in the Table 9 evidence README; the manuscript itself has not been modified.

The archive is deliberately selective: seed-123 prediction rows were not supplied; seed-42 and seed-2024 prediction CSVs were supplied but remain outside the repository archive; fitted PCA/SVM objects, feature tensors, and checkpoints are not included. This is an artifact-consistency audit, not fresh training or independent end-to-end reproduction. The FER+ dataset is not included. Keep this repository private until the reviewer/reproducibility workflow is finalized.
