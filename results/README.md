# Experimental Results

This directory documents experimental result summaries and their verification status for the FER+ facial emotion recognition framework.

## Current Status

A PCA-141 per-seed metrics CSV is included as a transcription of previously inspected local summaries. Raw per-run JSON files, test predictions, confusion matrices, fitted PCA objects, and classifier artifacts are not included in this repository.

The repository's experimental source code is maintained in the `src/` directory.

## Verification Status

The following software-level checks have been completed:

- Python syntax compilation for all 22 source files.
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
