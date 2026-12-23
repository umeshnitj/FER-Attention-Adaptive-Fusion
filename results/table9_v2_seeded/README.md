# Manuscript Table 9 — V2 three-seed source evidence

This folder archives selected source outputs supplied from the user's existing local FER+ experiment folders. It documents the variable-dimensional V2 runs used for the manuscript's three-seed result; it is a distinct experiment from the fixed-PCA-141 A1–A4 follow-up and from the seed-42 component ablation.

## Archived files

- `seed42/`: validation grid results, selected validation configuration, final test metrics, and test confusion matrix.
- `seed123/`: eight-configuration validation grid, final results JSON (including the saved confusion matrix), and confusion matrix CSV.
- `seed2024/`: eight-configuration validation grid, final results JSON (including the saved confusion matrix), confusion matrix CSV, and publication-figure metrics summary.
- `pca_seed42/`: PCA summary for the seed-42 V2 run.

The seed-2024 validation-grid file was named `validation_grid (2).json` in the supplied ZIP; it is stored here as `validation_grid.json` for consistent naming. JSON formatting was normalized during archival; metric values and configuration records were retained.

## Audit performed on supplied ZIP

All three seeds have 3,285 test examples and an 8 × 8 confusion matrix. The following checks were independently repeated from the supplied files:

| Check | Seed 42 | Seed 123 | Seed 2024 |
|---|---|---|---|
| PCA dimension recorded | 135 | 117 | 143 |
| Validation grid has 8 configurations | PASS | PASS | PASS |
| Selected configuration is validation Macro-F1 maximum | PASS | PASS | PASS |
| Confusion matrix total = 3,285 | PASS | PASS | PASS |
| Recomputed accuracy agrees with saved JSON | PASS | PASS | PASS |
| Recomputed Macro-F1 agrees with saved JSON | PASS | PASS | PASS |
| Recomputed balanced accuracy agrees with saved JSON | PASS | PASS | PASS |
| Saved JSON confusion matrix agrees with CSV | n/a | PASS | PASS |

For seed 42, the final-results JSON does not embed a confusion matrix; its metrics were recalculated from the archived confusion-matrix CSV. For seeds 123 and 2024, the saved JSON confusion matrices were also compared with their CSV files.

Seed-42 PCA metadata records 512 input dimensions, 135 output components, 95.03257% explained variance, and PCA fit on TRAIN ONLY. Seeds 123 and 2024 declare PCA fit on TRAIN ONLY in their final-results JSON files.

## Limitations

- The seed-123 prediction-level CSV was not included in the supplied ZIP. Its metrics were recalculated from its saved confusion matrix, not from individual prediction rows.
- The seed-2024 prediction-and-score CSV and seed-42 prediction CSV were present in the supplied ZIP but are not included in this compact source-evidence archive. They remain in the user's local experiment folders.
- Full PCA objects/tensors, SVM model objects, feature tensors, and model checkpoints are not archived here.
- This is an artifact-consistency audit of existing saved outputs. It is not fresh training, nor an independent end-to-end reproduction from raw FER+ images.

## Per-seed results

| Seed | PCA dimensions | Accuracy (%) | Macro-F1 (%) | Balanced accuracy (%) |
|---:|---:|---:|---:|---:|
| 42 | 135 | 78.1431 | 66.2437 | 60.9037 |
| 123 | 117 | 76.8950 | 65.1138 | 60.7188 |
| 2024 | 143 | 77.4125 | 66.6926 | 61.5017 |

Recalculated directly from the full-precision per-seed JSON values (mean ± sample SD, n−1): accuracy **77.48351091 ± 0.62707314%**, Macro-F1 **66.01669103 ± 0.81352330%**, and balanced accuracy **61.04137714 ± 0.40921074%**. At two decimal places these become **77.48 ± 0.63%**, **66.02 ± 0.81%**, and **61.04 ± 0.41%**. The locked manuscript version dated 10 December 2026 reports Macro-F1 as **66.01 ± 0.81%** in its abstract, Introduction, Table 9, and Table 10. That value is not the conventional two-decimal rounding of the mean computed from the archived full-precision JSON values; the recommended correction is **66.02 ± 0.81%** in all four locations. This is a numerical consistency correction only; no experimental result or per-seed value changes.

## Dataset and privacy

The FER+ dataset is not included. Only selected derived experiment summaries and evaluation outputs are archived. The repository is intended to remain private until the manuscript/reviewer workflow and reproducibility package are finalized.
