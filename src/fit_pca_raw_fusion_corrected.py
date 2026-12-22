"""Fit raw-fusion PCA on the frozen FER+ training split only."""
from pathlib import Path
import json
import time
import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA

# Supports execution from either the repository root or src/.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
FUSION_DIR = PROJECT_ROOT / "features" / "raw_fusion"
PCA_DIR = PROJECT_ROOT / "features" / "pca_raw_fusion"
PCA_VARIANCE = 0.95
EXPECTED = {"train": 26040, "validation": 3316, "test": 3285}
EXPECTED_RAW_DIM = 8192


def load_split(name):
    path = FUSION_DIR / f"raw_fused_{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} feature file: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or not {"features", "labels"}.issubset(data):
        raise ValueError(f"{path} must contain 'features' and 'labels'.")
    X = data["features"].detach().cpu().numpy().astype(np.float32, copy=False)
    y = data["labels"].detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    if X.ndim != 2 or X.shape[1] != EXPECTED_RAW_DIM:
        raise ValueError(f"{name}: expected 2-D 8192-D features, got {X.shape}")
    if len(X) != EXPECTED[name] or len(y) != EXPECTED[name]:
        raise ValueError(f"{name}: expected {EXPECTED[name]} rows, got X={len(X)}, y={len(y)}")
    if len(X) != len(y):
        raise ValueError(f"{name}: feature/label count mismatch")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: features contain NaN or Inf")
    if not np.isin(y, np.arange(8)).all():
        raise ValueError(f"{name}: labels must be integer IDs 0..7")
    if set(np.unique(y)) != set(range(8)):
        raise ValueError(f"{name}: expected all eight classes, found {np.unique(y).tolist()}")
    return X, y


def main():
    print("=" * 70)
    print("PCA — RAW MULTI-BACKBONE FUSION (TRAIN-ONLY FIT)")
    print("Project root:", PROJECT_ROOT)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")
    X_test, y_test = load_split("test")
    print("Loaded:", X_train.shape, X_val.shape, X_test.shape)

    # Never overwrite a prior experiment's artifacts.
    outputs = [PCA_DIR / "pca_95percent.joblib", PCA_DIR / "train_pca.npz",
               PCA_DIR / "validation_pca.npz", PCA_DIR / "test_pca.npz",
               PCA_DIR / "pca_summary.json"]
    existing = [str(x) for x in outputs if x.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing PCA artifacts:\n" + "\n".join(existing))
    PCA_DIR.mkdir(parents=True, exist_ok=True)

    print("Fitting PCA on TRAIN ONLY; target variance:", PCA_VARIANCE)
    start = time.time()
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="auto", random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    elapsed = (time.time() - start) / 60
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test)
    print("PCA dimensions:", X_train.shape[1], "->", X_train_pca.shape[1])
    print("Explained variance:", float(pca.explained_variance_ratio_.sum()))
    print("Fit time (minutes):", round(elapsed, 2))

    joblib.dump(pca, outputs[0])
    np.savez_compressed(outputs[1], X=X_train_pca, y=y_train)
    np.savez_compressed(outputs[2], X=X_val_pca, y=y_val)
    np.savez_compressed(outputs[3], X=X_test_pca, y=y_test)
    summary = {
        "original_dimension": int(X_train.shape[1]),
        "pca_dimension": int(X_train_pca.shape[1]),
        "target_variance": PCA_VARIANCE,
        "actual_variance": float(pca.explained_variance_ratio_.sum()),
        "train_samples": int(len(X_train_pca)),
        "validation_samples": int(len(X_val_pca)),
        "test_samples": int(len(X_test_pca)),
        "fit_on": "TRAIN ONLY",
        "random_state": 42,
        "fit_time_minutes": elapsed,
    }
    outputs[4].write_text(json.dumps(summary, indent=4), encoding="utf-8")
    print("Saved PCA model, transformed splits, and summary to:", PCA_DIR)


if __name__ == "__main__":
    main()
