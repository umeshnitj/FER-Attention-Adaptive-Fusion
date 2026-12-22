# Experimental Workflows

This directory is reserved for documentation of the experimental workflows associated with the FER+ facial emotion recognition framework.

## Current Status

No standalone experiment scripts or workflow configuration files are currently provided in this directory.

The experiment implementations are maintained in the `src/` directory.

These implementations cover the following areas:

- Multi-backbone feature extraction
- Raw feature fusion
- Attention-guided adaptive feature fusion
- PCA-based dimensionality reduction
- RBF-SVM classification
- Controlled ablation experiments
- Feature alignment and consistency checks

## Experiment Execution

Users should refer to the corresponding Python scripts in `src/` for implementation details and experiment-specific settings.

The execution order, required input features, dataset configuration, and output directories should be checked in the relevant source scripts before running an experiment.

## Reproducibility Status

The repository has undergone Python syntax compilation and path regression testing.

However, complete dataset-based execution and independent reproduction of all previously reported experimental results have not yet been verified.

**Note:** This directory currently provides workflow documentation only. It does not contain independently executable experiment pipelines.
