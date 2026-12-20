# Adaptive Multi-Backbone Facial Emotion Recognition Using Attention-Guided Feature Fusion and RBF-SVM

This repository contains the implementation of an adaptive multi-backbone facial emotion recognition framework using attention-guided feature fusion and an RBF-SVM classifier.

## Project Overview

The framework integrates deep features extracted from three CNN backbones:

- ResNet50
- VGG16
- InceptionV3

The extracted representations are combined using feature fusion strategies and evaluated using PCA-based dimensionality reduction and an RBF-SVM classifier.

## Dataset

The experiments use the FER+ facial expression recognition dataset.

The dataset is not redistributed in this repository. Users must obtain the dataset from its original source and follow the dataset access and usage conditions.

## Experimental Configuration

- Feature dimension before PCA: 8192
- PCA target explained variance: 95%
- Raw-fusion PCA dimension: 686
- Classifier: RBF-SVM
- Hyperparameter selection: Validation Macro-F1
- PCA fitting: Training data only

## Reproducibility

Implementation scripts, environment specifications, and instructions for reproducing the experiments will be provided in this repository.

## Software Environment

The exact Python, PyTorch, CUDA, scikit-learn, and other dependency versions will be documented after environment verification.

## Citation

Citation information will be added after the associated manuscript is finalized.

## Repository Status

This repository is currently being organized and verified for reproducibility.
