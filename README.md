# Adaptive Multi-Backbone Facial Emotion Recognition Using Attention-Guided Feature Fusion and RBF-SVM

This repository contains the source code and experimental implementation of an adaptive multi-backbone facial emotion recognition framework using attention-guided feature fusion, PCA-based dimensionality reduction, and an RBF-SVM classifier.

## 1. Project Overview

The framework investigates deep feature representations extracted from three convolutional neural network (CNN) architectures:

- ResNet50
- VGG16
- InceptionV3

The extracted representations are combined using feature fusion strategies. PCA-based dimensionality reduction and an RBF-SVM classifier are subsequently used for facial emotion classification.

The repository is organized to support feature extraction, experimental evaluation, controlled ablation studies, and reproducibility.

## 2. Dataset

The experiments use the FER+ facial expression recognition dataset.

**The dataset is not redistributed in this repository.** Users must obtain it independently from its original source and comply with the applicable access and usage conditions.

### Local Dataset Configuration

The dataset location is configured through the `FER_DATA_DIR` environment variable. The dataset must remain outside the GitHub repository.

**Windows PowerShell**
```powershell
$env:FER_DATA_DIR = "D:\Datasets\FERPlus"
```

**Linux**
```bash
export FER_DATA_DIR="/path/to/FERPlus"
```

The configured directory must follow the structure expected by the relevant implementation scripts.

## 3. Experimental Configuration

The principal raw-fusion configuration includes:

| Parameter | Configuration |
|---|---|
| Feature extraction backbones | ResNet50, VGG16, InceptionV3 |
| Combined feature dimension | 8192 |
| PCA target explained variance | 95% |
| Raw-fusion PCA dimension | 686 |
| Classifier | RBF-SVM |
| Hyperparameter selection | Validation Macro-F1 |
| PCA fitting | Training features only |

Individual adaptive-fusion and ablation experiments may use different configurations. Refer to the corresponding source scripts and experiment documentation for their specific settings.

## 4. Repository Structure

```text
FER-Attention-Adaptive-Fusion/
│
├── configs/
├── docs/
├── experiments/
├── results/
├── src/
│   └── Python implementation scripts
│
├── README.md
└── .gitignore
```

- `src/`: Feature extraction, fusion, PCA, classification, and ablation scripts.
- `configs/`: Experimental configuration files.
- `docs/`: Project and methodological documentation.
- `experiments/`: Experiment-related materials.
- `results/`: Experimental result documentation and outputs.

## 5. Software Environment

The implementation uses Python and deep learning and machine learning libraries.

Exact dependency versions and hardware/software compatibility requirements are subject to environment verification. Users should consult the repository's verified environment specifications before attempting full reproduction.

## 6. Reproducibility Guidelines

The following practices should be maintained:

- Keep training, validation, and test partitions separate.
- Fit PCA using training features only.
- Perform hyperparameter selection using validation data.
- Reserve the test set for final evaluation.
- Preserve the original dataset and split assignments.
- Maintain consistent feature and label ordering.
- Record random seeds and experimental configurations.
- Report only results generated and verified by the implementation.

For feature-based experiments, sample ordering and label alignment must be maintained throughout feature extraction, fusion, dimensionality reduction, and classification.

## 7. Source Code and Execution

The implementation scripts are available in the `src/` directory.

Configure the local dataset location using `FER_DATA_DIR` before running the relevant scripts. Experiment-specific execution workflows and commands must be followed according to the corresponding verified implementation and configuration.

**Note:** A complete, dataset-based execution workflow has not yet been independently verified. Therefore, the source scripts should not be interpreted as an independently validated reproduction of every previously reported experimental result.

## 8. Verification Status

The source-code package has undergone static syntax and Abstract Syntax Tree (AST) checks.

| Verification item | Current status |
|---|---|
| Python syntax and AST checks | Passed for 19 Python source files |
| Identified repository/data-path corrections | Applied |
| Dataset-based execution | Not yet verified |
| Complete training reruns | Not performed |
| Historical metric reproduction | Not independently verified |
| Feature sample-identity alignment | Additional verification required where sample identifiers are unavailable |

Static code checks establish basic source-code validity but do not establish successful dataset execution or reproduction of historical experimental metrics.

## 9. Data and Code Availability

The source code is maintained in this repository.

The FER+ dataset is not redistributed. Users must obtain it independently and configure its local location using `FER_DATA_DIR`.

Dataset files, trained checkpoints, and other restricted or large experimental artifacts are excluded from this repository.

## 10. Citation

Citation information will be updated after the associated manuscript is finalized and its publication details become available.

## 11. Repository Status

This repository is maintained for research transparency and reproducibility. The source-code package and its experimental workflows are undergoing verification. Additional verified environment specifications and execution instructions will be incorporated as the reproducibility audit progresses.
