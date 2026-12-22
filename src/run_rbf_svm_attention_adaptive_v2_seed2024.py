#!/usr/bin/env python3
"""Leakage-controlled RBF-SVM evaluation for FER+ V2 seed 2024.

Expected PCA artifacts are produced by fit_pca_attention_adaptive_v2_seed2024.py.
Supports the historical Seed-42 NPZ format and the PT format used by
Seeds 123/2024 (and newer PCA exports). Does not rerun feature extraction/PCA.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import joblib
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.svm import SVC

FEATURE_SEED = 2024
SVM_RANDOM_STATE = 42
CLASS_NAMES = [
    "anger", "contempt", "disgust", "fear",
    "happiness", "neutral", "sadness", "surprise",
]
EXPECTED_SAMPLES = {"train": 26040, "validation": 3316, "test": 3285}
C_VALUES = [1, 10]
GAMMA_VALUES = ["scale", 0.001]
CLASS_WEIGHTS = [None, "balanced"]


def project_root() -> Path:
    here = Path(__file__).resolve().parent
    return here.parent if here.name.lower() == "src" else here


ROOT = project_root()
FERPLUS_DIR = ROOT / "datasets" / "FERPlus"
PCA_DIR = FERPLUS_DIR / "features" / f"pca_attention_adaptive_fusion_v2_seed{FEATURE_SEED}"
RESULT_DIR = FERPLUS_DIR / "results" / f"rbf_svm_attention_adaptive_v2_seed{FEATURE_SEED}"


def load_split(split: str):
    """Load one PCA split from NPZ or PT, preferring PT for newer exports."""
    stem = {"train": "train_pca", "validation": "validation_pca", "test": "test_pca"}[split]
    candidates = [PCA_DIR / f"{stem}.pt", PCA_DIR / f"{stem}.npz"]
    if FEATURE_SEED == 42:
        candidates = [PCA_DIR / f"{stem}.npz", PCA_DIR / f"{stem}.pt"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        expected = " or ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Missing PCA {split} file. Expected: {expected}")

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if not {"features", "labels"}.issubset(data.files):
                raise ValueError(f"{path} must contain features and labels")
            X, y = data["features"], data["labels"]
    else:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or not {"features", "labels"}.issubset(data):
            raise ValueError(f"{path} must be a dictionary with features and labels")
        X, y = data["features"], data["labels"]
        if torch.is_tensor(X): X = X.detach().cpu().numpy()
        if torch.is_tensor(y): y = y.detach().cpu().numpy()

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if X.ndim != 2:
        raise ValueError(f"{split} features must be 2-D; got {X.shape}")
    if len(X) != len(y):
        raise ValueError(f"{split} feature/label count mismatch: {len(X)} vs {len(y)}")
    if len(X) != EXPECTED_SAMPLES[split]:
        raise ValueError(f"{split} expected {EXPECTED_SAMPLES[split]} samples; found {len(X)}")
    if not np.isfinite(X).all():
        raise ValueError(f"{split} features contain NaN or Inf")
    if not np.isin(y, np.arange(len(CLASS_NAMES))).all():
        bad = np.unique(y[~np.isin(y, np.arange(len(CLASS_NAMES)))])
        raise ValueError(f"{split} has class IDs outside 0..7: {bad.tolist()}")
    return X, y, str(path)


def main():
    if not PCA_DIR.is_dir():
        raise FileNotFoundError(f"PCA directory not found: {PCA_DIR}")
    X_train, y_train, train_path = load_split("train")
    X_val, y_val, val_path = load_split("validation")
    X_test, y_test, test_path = load_split("test")
    dims = {X_train.shape[1], X_val.shape[1], X_test.shape[1]}
    if len(dims) != 1:
        raise ValueError(f"PCA feature dimensions differ across splits: {sorted(dims)}")
    if not np.array_equal(np.unique(y_train), np.unique(y_val)) or not np.array_equal(np.unique(y_train), np.unique(y_test)):
        raise ValueError("Class IDs present in train/validation/test are inconsistent")

    print("=" * 78)
    print(f"FER+ V2 FEATURE SEED {FEATURE_SEED} — RBF-SVM")
    print("=" * 78)
    print(f"Project root: {ROOT}")
    print(f"PCA input:    {PCA_DIR}")
    print(f"Output:       {RESULT_DIR}")
    print(f"Shapes: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    print("Grid: C=[1,10], gamma=['scale',0.001], class_weight=[None,'balanced']")
    print("Selection: validation Macro-F1; test is held out until final evaluation.")

    grid_results = []
    best_score = -1.0
    best_params = None
    for class_weight in CLASS_WEIGHTS:
        for C in C_VALUES:
            for gamma in GAMMA_VALUES:
                model = SVC(kernel="rbf", C=C, gamma=gamma,
                            class_weight=class_weight, cache_size=6000,
                            probability=False, random_state=SVM_RANDOM_STATE)
                start = time.time()
                model.fit(X_train, y_train)
                pred = model.predict(X_val)
                score = f1_score(y_val, pred, average="macro", zero_division=0)
                row = {
                    "C": C, "gamma": gamma, "class_weight": class_weight,
                    "val_accuracy": float(accuracy_score(y_val, pred)),
                    "val_macro_precision": float(precision_score(y_val, pred, average="macro", zero_division=0)),
                    "val_macro_recall": float(recall_score(y_val, pred, average="macro", zero_division=0)),
                    "val_macro_f1": float(score),
                    "val_balanced_accuracy": float(balanced_accuracy_score(y_val, pred)),
                    "fit_predict_seconds": float(time.time() - start),
                }
                grid_results.append(row)
                print(f"{len(grid_results)}/8 C={C}, gamma={gamma}, class_weight={class_weight} | val Macro-F1={score:.6f}")
                if score > best_score:
                    best_score, best_params = score, {"C": C, "gamma": gamma, "class_weight": class_weight}

    # Preserve the established protocol: refit selected configuration on TRAIN ONLY.
    final_model = SVC(kernel="rbf", C=best_params["C"], gamma=best_params["gamma"],
                      class_weight=best_params["class_weight"], cache_size=6000,
                      probability=False, random_state=SVM_RANDOM_STATE)
    start = time.time()
    final_model.fit(X_train, y_train)
    fit_seconds = time.time() - start

    # First and only use of test predictions in this script.
    test_pred = final_model.predict(X_test)
    cm = confusion_matrix(y_test, test_pred, labels=np.arange(len(CLASS_NAMES)))
    report_dict = classification_report(y_test, test_pred,
        labels=np.arange(len(CLASS_NAMES)), target_names=CLASS_NAMES,
        output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "macro_precision": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed_training": FEATURE_SEED,
        "svm_random_state": SVM_RANDOM_STATE,
        "class_mapping": {str(i): name for i, name in enumerate(CLASS_NAMES)},
        "feature_source": f"V2 attention adaptive fusion seed{FEATURE_SEED}",
        "pca_dimensions": int(X_train.shape[1]),
        "pca_fitted_on": "TRAIN ONLY",
        "kernel": "rbf",
        "grid": {"C": C_VALUES, "gamma": GAMMA_VALUES, "class_weight": CLASS_WEIGHTS},
        "selection_metric": "validation_macro_f1",
        "best_parameters": best_params,
        "validation": {"macro_f1": float(best_score)},
        "test": metrics,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "sample_counts": EXPECTED_SAMPLES,
        "input_files": {"train": train_path, "validation": val_path, "test": test_path},
        "final_train_fit_seconds": float(fit_seconds),
    }
    with (RESULT_DIR / "validation_grid.json").open("w", encoding="utf-8") as f:
        json.dump(grid_results, f, indent=2)
    with (RESULT_DIR / "final_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    np.savetxt(RESULT_DIR / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    np.savetxt(RESULT_DIR / "test_predictions.csv",
               np.column_stack((y_test, test_pred)), delimiter=",", fmt="%d",
               header="true_label,predicted_label", comments="")
    joblib.dump(final_model, RESULT_DIR / "best_rbf_svm.joblib")

    print("\nBest validation config:", best_params)
    print(f"Validation Macro-F1: {best_score:.6f}")
    print("Test metrics:", json.dumps(metrics, indent=2))
    print("Saved results:", RESULT_DIR)


if __name__ == "__main__":
    main()
