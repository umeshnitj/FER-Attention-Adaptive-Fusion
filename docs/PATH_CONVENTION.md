# FER+ repository path convention

The GitHub repository contains source code and documentation. FER+ data and generated experiment artifacts remain outside GitHub.

## Environment variables

- `FER_REPO_ROOT`: path to the local clone of `FER-Attention-Adaptive-Fusion` (optional; inferred from `src/` when scripts are run from the clone).
- `FER_DATA_DIR`: path to the external FER+ working directory (recommended and normally required for the real dataset).
### PCA script root configuration

The three PCA experiment scripts also support the `--project-root` command-line argument.

When `FER_DATA_DIR` is explicitly configured, that external data directory takes priority. Otherwise, the PCA scripts resolve the default dataset directory as:

`<project-root>/datasets/FERPlus`

This option allows the repository root to be specified explicitly without changing the experiment configuration or PCA computation.

Example PowerShell setup:

```powershell
$env:FER_REPO_ROOT = "C:\Research\FER-Attention-Adaptive-Fusion"
$env:FER_DATA_DIR  = "D:\Datasets\FERPlus"
```

Expected external data layout:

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
│   ├── resnet50_train.pt
│   ├── vgg16_train.pt
│   ├── inception_v3_train.pt
│   └── ... generated feature/PCA/ablation artifacts ...
└── results/
    └── ... generated experiment outputs ...
```

The code fallback, intended only for a colocated development setup, is `<FER_REPO_ROOT>/datasets/FERPlus`. No script should interpret the repository's `src/` directory as the dataset directory. `fer_paths.py` is the single path resolver used by all 19 experiment/verification scripts.

## Safety and reproducibility

- Do not upload FER+ images, metadata, feature tensors, checkpoints, or generated result artifacts to the GitHub source repository.
- Existing output-overwrite protections and explicit CLI overrides are retained.
- This path-only correction does not claim that training or historical metrics have been reproduced. Run data-dependent checks only on the user's local FER+ data.
