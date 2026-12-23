"""Audit the A0 raw-fusion PCA/RBF-SVM evidence without retraining.

Run from the repository root after setting FER_DATA_DIR to the frozen FER+
data directory. This script reads existing artifacts only.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fer_paths import get_data_root


EXPECTED = {"train": 26040, "validation": 3316, "test": 3285}
CLASS_NAMES = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
TOL = 5e-6


def close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=TOL)


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    required = {"true_label", "predicted_label", "true_class", "predicted_class"}
    if not required.issubset(frame.columns):
        raise AssertionError(f"Prediction CSV missing columns: {sorted(required - set(frame.columns))}")
    if len(frame) != EXPECTED["test"]:
        raise AssertionError(f"Expected {EXPECTED['test']} test rows, found {len(frame)}")
    y_true = frame["true_label"].to_numpy(dtype=int)
    y_pred = frame["predicted_label"].to_numpy(dtype=int)
    if not (np.isin(y_true, np.arange(8)).all() and np.isin(y_pred, np.arange(8)).all()):
        raise AssertionError("Prediction labels must be in 0..7")
    expected_true = np.array(CLASS_NAMES)[y_true]
    expected_pred = np.array(CLASS_NAMES)[y_pred]
    if not np.array_equal(frame["true_class"].astype(str).to_numpy(), expected_true):
        raise AssertionError("true_class strings do not match true_label IDs")
    if not np.array_equal(frame["predicted_class"].astype(str).to_numpy(), expected_pred):
        raise AssertionError("predicted_class strings do not match predicted_label IDs")
    return y_true, y_pred


def audit(data_root: Path, repo_root: Path) -> None:
    pca_dir = data_root / "features" / "pca_raw_fusion"
    result_dir = data_root / "results" / "rbf_svm_baseline"
    required = [
        pca_dir / "pca_summary.json",
        pca_dir / "train_pca.npz",
        pca_dir / "validation_pca.npz",
        pca_dir / "test_pca.npz",
        result_dir / "validation_results.csv",
        result_dir / "best_validation_config.json",
        result_dir / "final_test_results.json",
        result_dir / "test_predictions.csv",
        result_dir / "test_confusion_matrix.csv",
        result_dir / "test_classification_report.txt",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing A0 evidence artifacts:\n" + "\n".join(missing))

    pca = json.loads((pca_dir / "pca_summary.json").read_text(encoding="utf-8"))
    final = json.loads((result_dir / "final_test_results.json").read_text(encoding="utf-8"))
    best = json.loads((result_dir / "best_validation_config.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(result_dir / "validation_results.csv")

    assert pca["original_dimension"] == 8192
    assert pca["pca_dimension"] == 686
    assert pca["fit_on"] == "TRAIN ONLY"
    assert final["raw_feature_dimension"] == 8192
    assert final["pca_dimension"] == 686
    assert final["pca_fitted_on"] == "TRAIN ONLY"
    assert final["test_used_for_hyperparameter_selection"] is False
    assert best["test_used_for_selection"] is False
    assert best["selection_metric"] == "validation_macro_f1"
    assert best["kernel"] == "rbf"

    # Confirm the PCA split files have the expected shapes and labels.
    for split, filename in (("train", "train_pca.npz"), ("validation", "validation_pca.npz"), ("test", "test_pca.npz")):
        with np.load(pca_dir / filename) as z:
            X, y = z["X"], z["y"]
            assert X.shape == (EXPECTED[split], 686), (split, X.shape)
            assert y.shape == (EXPECTED[split],), (split, y.shape)
            assert np.isfinite(X).all(), f"{split}: non-finite PCA features"
            assert np.isin(y, np.arange(8)).all(), f"{split}: invalid labels"
            assert set(np.unique(y)) == set(range(8)), f"{split}: missing class"

    if len(grid) != 8:
        raise AssertionError(f"Expected exactly 8 validation configurations, found {len(grid)}")
    if grid[["C", "gamma", "class_weight"]].astype(str).duplicated().any():
        raise AssertionError("Duplicate SVM hyperparameter configurations")
    if not {"validation_f1_macro", "C", "gamma", "class_weight"}.issubset(grid.columns):
        raise AssertionError("Validation grid missing required selection columns")
    selected = grid.loc[grid["validation_f1_macro"].idxmax()]
    # The training script stores the selected hyperparameters and selection
    # protocol in best_validation_config.json; it does not store the best
    # validation score there. Verify the selected row against those saved
    # hyperparameters, and independently confirm it is the grid maximum.
    if not close(selected["C"], best["C"]) or str(selected["gamma"]) != str(best["gamma"]):
        raise AssertionError("Saved best SVM hyperparameters differ from validation-grid maximum")
    selected_weight = None if str(selected["class_weight"]) in ("None", "nan") else str(selected["class_weight"])
    if selected_weight != best["class_weight"]:
        raise AssertionError("Saved class_weight differs from validation grid")

    y_true, y_pred = load_predictions(result_dir / "test_predictions.csv")
    calculated = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": __import__("sklearn.metrics", fromlist=["precision_score"]).precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": __import__("sklearn.metrics", fromlist=["recall_score"]).recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    for name, value in calculated.items():
        if not close(value, final["test_metrics"][name]):
            raise AssertionError(f"{name} mismatch: predictions={value:.10f}, JSON={final['test_metrics'][name]:.10f}")

    saved_cm = pd.read_csv(result_dir / "test_confusion_matrix.csv", index_col=0)
    if list(saved_cm.index) != CLASS_NAMES or list(saved_cm.columns) != CLASS_NAMES:
        raise AssertionError("Confusion matrix class order mismatch")
    computed_cm = confusion_matrix(y_true, y_pred, labels=np.arange(8))
    if not np.array_equal(saved_cm.to_numpy(dtype=int), computed_cm):
        raise AssertionError("Saved confusion matrix does not match test predictions")

    if not close(final["pca_explained_variance"], pca["actual_variance"]):
        raise AssertionError("PCA explained variance mismatch between SVM JSON and PCA summary")
    print("PASS A0: PCA metadata, split tensors, validation selection, test metrics, predictions and confusion matrix agree.")
    print(f"PCA: 8192 -> 686; explained variance={pca['actual_variance']:.8f}")
    print(f"Test rows: {len(y_true)}; accuracy={calculated['accuracy']:.6f}; Macro-F1={calculated['f1_macro']:.6f}; balanced accuracy={calculated['balanced_accuracy']:.6f}")
    print("Note: this is an artifact-consistency audit, not fresh training or independent reproduction.")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = get_data_root(__file__)
    audit(data_root, repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
