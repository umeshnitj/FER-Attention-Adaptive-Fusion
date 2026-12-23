# FER+ Reproducibility Workflow

This document describes the source-code workflow for the FER+ experiments in this repository. It is an execution guide derived from the current scripts; it is **not** a claim that a fresh end-to-end run has been completed on another machine.

## 1. Repository and data locations

Keep the repository clone and FER+ working data separate. Do not commit the dataset, extracted images, feature tensors, checkpoints, or generated experiment outputs.

The data directory must contain:

```text
FERPlus/
├── train_metadata.csv
├── validation_metadata.csv
├── test_metadata.csv
├── generated/
│   ├── FER2013Train/
│   ├── FER2013Valid/
│   └── FER2013Test/
├── features/
└── results/
```

Each metadata CSV must include `image_name` and integer `label` columns. Image names must resolve inside the corresponding split image folder. The feature extraction script validates missing files, duplicate names, labels, feature dimensions, and saved metadata alignment.

Set the repository and external data paths before running scripts.

### Windows PowerShell

Run from the repository root:

```powershell
$env:FER_REPO_ROOT = (Get-Location).Path
$env:FER_DATA_DIR = "D:\Datasets\FERPlus"
```

### Linux

Run from the repository root:

```bash
export FER_REPO_ROOT="$(pwd)"
export FER_DATA_DIR="/path/to/FERPlus"
```

If `FER_DATA_DIR` is not set, scripts using `fer_paths.py` fall back to `<repository-root>/datasets/FERPlus`. An explicit `FER_DATA_DIR` takes priority.

## 2. Python environment

Use Python 3.10 or newer. Install the core Python dependencies from the repository root:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `requirements.txt` file lists NumPy, pandas, Pillow, scikit-learn, joblib, and pytest. Install **PyTorch and torchvision separately** using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) so that the selected packages match the operating system, Python version, and CPU/CUDA configuration:

```bash
python -c "import torch, torchvision; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('CUDA available', torch.cuda.is_available())"
```

The repository does not yet provide a fully pinned, independently verified dependency lockfile. The unpinned core requirements file is an installation starting point, not a guarantee of bit-for-bit environment reproduction. Record the actual Python, PyTorch, torchvision, NumPy, pandas, Pillow, scikit-learn, joblib, CUDA, and GPU versions used for each reported run.

The feature extractor loads the default pretrained torchvision weights for ResNet50, VGG16, and InceptionV3. The first run may therefore require network access to download pretrained weights, unless they are already cached.

## 3. Extract multi-backbone features

With the FER+ metadata and image folders in place, run from the repository root:

```powershell
python .\src\extract_multibackbone_features.py
```

The equivalent command on Linux is:

```bash
python ./src/extract_multibackbone_features.py
```

The script extracts frozen pretrained features for train, validation, and test splits and writes them under:

```text
<FER_DATA_DIR>/features/
├── resnet50_train.pt
├── resnet50_validation.pt
├── resnet50_test.pt
├── vgg16_train.pt
├── vgg16_validation.pt
├── vgg16_test.pt
├── inception_v3_train.pt
├── inception_v3_validation.pt
├── inception_v3_test.pt
└── corresponding *_metadata.csv files
```

Expected feature dimensions are ResNet50 = 2048, VGG16 = 4096, and InceptionV3 = 2048. The extractor saves labels and sample indices with each tensor and checks label alignment against the metadata. Existing outputs are skipped only when both tensor and metadata pass its validation; invalid or incomplete pairs are regenerated.

## 4. Train the matched-dimensional A1–A4 ablations

The matched ablation generator consumes the nine backbone feature tensors from Section 3. It produces four variants, each with 512-dimensional fused features:

- A1: Projection + Common Compression
- A2: Projection + Channel Attention + Common Compression
- A3: Projection + Adaptive Gating + Fusion
- A4: Projection + Channel Attention + Adaptive Gating + Fusion

Run each seed separately. The script refuses to overwrite an existing seed output directory.

### Windows PowerShell

```powershell
$env:FER_SEED = "42"
python .\src\controlled_ablation_v2_matched.py

$env:FER_SEED = "123"
python .\src\controlled_ablation_v2_matched.py

$env:FER_SEED = "2024"
python .\src\controlled_ablation_v2_matched.py
```

### Linux

```bash
FER_SEED=42 python ./src/controlled_ablation_v2_matched.py
FER_SEED=123 python ./src/controlled_ablation_v2_matched.py
FER_SEED=2024 python ./src/controlled_ablation_v2_matched.py
```

Each run writes to:

```text
<FER_DATA_DIR>/features/controlled_ablation_matched_seed{42|123|2024}/
├── A1_projection/
├── A2_attention/
├── A3_adaptive/
├── A4_full/
├── experiment_config.json
└── ablation_summary.json
```

Each variant directory contains train, validation, and test fused feature tensors, the trained model checkpoint, training history, and a summary. Checkpoint selection is based on validation Macro-F1; the test split is not used for checkpoint selection.

## 5. Run common-dimensional PCA + RBF-SVM evaluation

After the corresponding matched-feature seed run has completed, run its matching evaluation script:

### Windows PowerShell

```powershell
python .\src\controlled_ablation_common_pca_svm_seed42.py
python .\src\controlled_ablation_common_pca_svm_seed123.py
python .\src\controlled_ablation_common_pca_svm_seed2024.py
```

### Linux

```bash
python ./src/controlled_ablation_common_pca_svm_seed42.py
python ./src/controlled_ablation_common_pca_svm_seed123.py
python ./src/controlled_ablation_common_pca_svm_seed2024.py
```

For each seed, the script evaluates all four variants at the same fixed PCA dimensions: 64, 128, and 141. PCA is fitted on the training features only. Eight RBF-SVM configurations are compared using validation Macro-F1. The selected configuration is then evaluated on the held-out test split.

Outputs are written under:

```text
<FER_DATA_DIR>/results/controlled_ablation_common_pca_seed{42|123|2024}/
```

Each variant/dimension run records PCA-transformed features, the fitted PCA transform, the validation grid, the selected validation configuration, test predictions, confusion matrix, final metrics, and fitted SVM. The script refuses to overwrite an existing seed result directory.

## 6. Separate raw-fusion baseline

The original raw-fusion baseline is a separate pipeline and should not be confused with the matched-dimensional A1–A4 comparison. Its scripts are:

1. `src/build_raw_fusion.py`
2. `src/fit_pca_raw_fusion.py`
3. `src/run_rbf_svm_baseline.py`

The raw-fusion pipeline uses an 8192-dimensional concatenated representation and its own PCA/SVM protocol. Its PCA dimension and results are not the fixed 64/128/141-dimensional matched-ablation results.

## 7. Reproducibility and interpretation safeguards

- Preserve the frozen train, validation, and test split assignments.
- Keep label encoding and sample order consistent across all backbones and variants.
- Do not fit PCA on validation or test features.
- Do not select checkpoints or SVM hyperparameters using test metrics.
- Do not treat the raw-fusion baseline as a matched-dimensional A1–A4 ablation.
- Keep all generated data artifacts outside the Git repository.
- Record the software/hardware environment, seed, configuration, and output summaries for each run.
- Existing-output protections are intentional. Do not delete or overwrite prior runs casually; use a new data directory or archive an existing run before intentionally regenerating it.

## 8. Current verification boundary

The repository's reported static checks and path regression tests establish syntax and path-resolution checks only. The previously inspected local workflow also includes tensor-level checks of the saved matched features. These checks do not replace a clean, independent end-to-end run from the documented commands.

Do not describe all experiments or historical manuscript metrics as independently reproduced solely because the scripts compile or path tests pass. A complete reproduction claim requires successful execution from the documented inputs and verification of the generated outputs and metrics.

## PCA-141 evidence audit (no retraining)

After the three seed-specific PCA–RBF-SVM runs have completed and their output folders are present under `FER_DATA_DIR/results/`, run the audit from the repository root:

```powershell
$env:FER_REPO_ROOT = (Get-Location).Path
$env:FER_DATA_DIR = "C:\path\to\FERPlus"
python -m pip install -r requirements.txt
python src/audit_pca141_evidence.py
```

The audit checks the 12 committed PCA-141 CSV rows against the corresponding per-run `final_results.json` files and each seed summary. It also checks that the chosen SVM configuration is the maximum validation Macro-F1 entry, that test data were not used for selection, that test metrics recomputed from `test_predictions.csv` match the JSON, and that `test_confusion_matrix.csv` matches those predictions.

This audit reads existing artifacts only; it does not retrain models or modify experiment outputs. It requires the original result folders for seeds 42, 123, and 2024. A missing artifact is reported as an audit failure rather than silently skipped. The audit script is not part of the lightweight GitHub Actions job because the private FER+ data and generated result artifacts are intentionally not stored in the repository.


### Recorded local audit outcome (23 December 2026)

The user ran `python src\audit_pca141_evidence.py` against the original local result folders. The script reported PASS for all four variants (A1_projection, A2_attention, A3_adaptive, A4_full) at PCA dimension 141 for each of seeds 42, 123, and 2024, followed by:

```text
Verified records: 12/12
AUDIT PASSED: CSV, final JSON, validation selection, predictions, and confusion matrices agree.
```

This establishes consistency of the existing PCA-141 evidence artifacts for those 12 seed/variant records. It does not establish a fresh model-training run, reproduction from the raw FER+ images, or verification of the PCA-64 and PCA-128 configurations. The raw per-run artifacts remain in the user's local data directory and are intentionally not committed to this repository.


## A0 raw-fusion evidence audit (no retraining)

After the raw-fusion PCA and RBF-SVM runs have completed, set `FER_REPO_ROOT` and `FER_DATA_DIR` as above, then run:

```powershell
python src/audit_a0_evidence.py
```

The audit expects the A0 outputs under `FER_DATA_DIR/features/pca_raw_fusion/` and `FER_DATA_DIR/results/rbf_svm_baseline/`. It checks the 8192-to-686 PCA metadata, TRAIN-only PCA flag, split tensor dimensions and row counts, all eight validation configurations, validation Macro-F1 selection, the held-out 3,285-row test predictions, recomputed test metrics, and the saved confusion matrix. It also verifies that class-name columns in the prediction file agree with their numeric labels.

This is an artifact-consistency check only; it does not retrain the PCA or SVM, and it cannot establish independent reproduction from raw images. The original A0 outputs are not currently committed to GitHub, so the audit requires the user's local FER+ data directory.


### Recorded A0 local audit outcome (23 December 2026)

The user ran `python src/audit_a0_evidence.py` against the original local A0 output folders. The audit passed and confirmed PCA metadata (8192 → 686; explained variance 0.95001978), split tensor shapes and row counts, validation-grid selection, test prediction/class-label alignment, recomputed test metrics (accuracy 0.778995, Macro-F1 0.670845, balanced accuracy 0.607332), and exact confusion-matrix agreement for 3,285 test rows. This is an artifact-consistency audit of existing saved outputs, not fresh training or independent reproduction from raw images. The raw outputs remain outside the Git repository.
