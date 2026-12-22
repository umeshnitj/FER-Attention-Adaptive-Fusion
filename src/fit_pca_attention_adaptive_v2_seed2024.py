#!/usr/bin/env python3
"""Train-only PCA (95% variance) for V2 FER+ fused features, seed 2024.

Run from repository root or from src/. Existing experiment outputs are protected:
use --overwrite only when intentionally regenerating PCA artifacts.
"""
from __future__ import annotations
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

SEED = 2024
FEATURE_FOLDER = f"attention_adaptive_fusion_v2_seed{SEED}"
OUTPUT_FOLDER = f"pca_attention_adaptive_fusion_v2_seed{SEED}"
EXPECTED_SPLIT_SIZES = {"train": 26040, "validation": 3316, "test": 3285}


from fer_paths import get_repo_root

def project_root() -> Path:
    return get_repo_root(__file__)


def data_root(root: Path | None = None) -> Path:
    """Resolve FER+ data directory.

    Priority:
      1. FER_DATA_DIR environment variable
      2. <project-root>/datasets/FERPlus
    """
    explicit = os.environ.get("FER_DATA_DIR", "").strip()

    if explicit:
        return Path(explicit).expanduser().resolve()

    repo_root = root if root is not None else project_root()
    return repo_root.expanduser().resolve() / "datasets" / "FERPlus"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project_root())
    parser.add_argument("--input-dir", type=Path, default=None,
                        help="Optional explicit directory containing the three *_fused.pt files")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Optional PCA output directory")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing an existing PCA output directory")
    return parser.parse_args()


def resolve_input(root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        candidates = [explicit.expanduser().resolve()]
    else:
        candidates = [
            data_root(root) / "features" / FEATURE_FOLDER,
        ]
        candidates = [p.resolve() for p in candidates]
    required = ("train_fused.pt", "validation_fused.pt", "test_fused.pt")
    valid = [p for p in candidates if all((p / f).is_file() for f in required)]
    if len(valid) == 0:
        details = "\n".join(f"  - {p}" for p in candidates)
        raise FileNotFoundError(
            f"Could not find all three fused-feature files for seed {SEED}. Checked:\n{details}\n"
            "Pass --input-dir with the exact feature directory."
        )
    if len(valid) > 1:
        details = "\n".join(f"  - {p}" for p in valid)
        raise RuntimeError(
            "More than one valid feature directory exists; refusing to guess:\n" + details +
            "\nPass --input-dir explicitly."
        )
    return valid[0]


def load_split(path: Path, split: str):
    # weights_only=True is compatible with the tensor/dict payload produced by V2.
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or "features" not in payload or "labels" not in payload:
        raise TypeError(f"{path} must contain a dict with 'features' and 'labels'.")
    features, labels = payload["features"], payload["labels"]
    if not isinstance(features, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError(f"{split} features and labels must both be torch tensors.")
    if features.ndim != 2:
        raise ValueError(f"{split} features must be 2-D; got {tuple(features.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"{split} labels must be 1-D; got {tuple(labels.shape)}")
    if len(features) != len(labels):
        raise ValueError(f"{split} feature/label count mismatch: {len(features)} vs {len(labels)}")
    if features.shape[1] != 512:
        raise ValueError(f"{split} expected 512-D V2 features; got {features.shape[1]}")
    x = features.detach().cpu().numpy().astype(np.float32, copy=False)
    y = labels.detach().cpu().numpy().astype(np.int64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"{split} features contain NaN or Inf values.")
    indices = payload.get("indices")
    if indices is not None:
        if not isinstance(indices, torch.Tensor) or indices.ndim != 1 or len(indices) != len(x):
            raise ValueError(f"{split} indices must be a 1-D tensor aligned with features.")
        indices = indices.detach().cpu().long()
    return x, y, indices


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(obj, temp_name)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def main():
    args = parse_args()
    root = args.project_root.expanduser().resolve()
    input_dir = resolve_input(root, args.input_dir)
    default_output = data_root(root) / "features" / OUTPUT_FOLDER
    output_dir = (args.output_dir.expanduser().resolve() if args.output_dir else default_output.resolve())

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory already contains files: {output_dir}\n"
            "No files were changed. Use --overwrite only if you intend to regenerate them."
        )

    print("=" * 72)
    print(f"V2 SEED {SEED} — PCA 95% (TRAIN FIT ONLY)")
    print("=" * 72)
    print(f"Project root: {root}")
    print(f"Input       : {input_dir}")
    print(f"Output      : {output_dir}")

    loaded = {}
    for split, filename in (("train", "train_fused.pt"),
                            ("validation", "validation_fused.pt"),
                            ("test", "test_fused.pt")):
        loaded[split] = load_split(input_dir / filename, split)
        x, y, _ = loaded[split]
        print(f"{split:10s}: features={x.shape}, labels={y.shape}")

    dims = {item[0].shape[1] for item in loaded.values()}
    if len(dims) != 1:
        raise ValueError(f"Feature dimensions differ across splits: {sorted(dims)}")
    # FER+ frozen split sizes are a useful guard against accidentally selecting another dataset.
    for split, expected in EXPECTED_SPLIT_SIZES.items():
        actual = len(loaded[split][0])
        if actual != expected:
            raise ValueError(
                f"Unexpected {split} sample count: {actual} (expected {expected}). "
                "Check that the correct frozen FER+ split features are selected."
            )

    x_train, y_train, i_train = loaded["train"]
    x_val, y_val, i_val = loaded["validation"]
    x_test, y_test, i_test = loaded["test"]

    start = time.time()
    pca = PCA(n_components=0.95, svd_solver="auto", random_state=42)
    x_train_pca = pca.fit_transform(x_train)  # FIT ONLY ON TRAIN
    x_val_pca = pca.transform(x_val)          # TRANSFORM ONLY
    x_test_pca = pca.transform(x_test)        # TRANSFORM ONLY
    elapsed = time.time() - start

    print(f"\nPCA dimensions: {pca.n_components_} / 512")
    print(f"Explained variance: {pca.explained_variance_ratio_.sum():.8f} "
          f"({pca.explained_variance_ratio_.sum()*100:.4f}%)")
    print(f"Elapsed: {elapsed:.2f} sec")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, x_pca, y, indices in (
        ("train", x_train_pca, y_train, i_train),
        ("validation", x_val_pca, y_val, i_val),
        ("test", x_test_pca, y_test, i_test),
    ):
        result = {"features": torch.from_numpy(x_pca.astype(np.float32)),
                  "labels": torch.from_numpy(y.copy())}
        if indices is not None:
            result["indices"] = indices
        atomic_torch_save(result, output_dir / f"{split}_pca.pt")

    model_payload = {
        "components": torch.from_numpy(pca.components_.astype(np.float32)),
        "mean": torch.from_numpy(pca.mean_.astype(np.float32)),
        "explained_variance_ratio": torch.from_numpy(pca.explained_variance_ratio_.astype(np.float32)),
        "n_components": int(pca.n_components_),
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "input_dimensions": int(x_train.shape[1]),
        "variance_target": 0.95,
        "fit_split": "train",
        "seed": SEED,
    }
    atomic_torch_save(model_payload, output_dir / "pca_model.pt")

    summary = {
        "seed": SEED,
        "method": "PCA",
        "variance_target": 0.95,
        "fit_split": "train_only",
        "input_dimensions": int(x_train.shape[1]),
        "pca_dimensions": int(pca.n_components_),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "split_shapes": {"train": list(x_train_pca.shape),
                         "validation": list(x_val_pca.shape),
                         "test": list(x_test_pca.shape)},
        "input_directory": str(input_dir),
    }
    summary_path = output_dir / "pca_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reload all artifacts and verify dimensions, sample counts, labels and optional indices.
    for split, expected_x, expected_y, expected_i in (
        ("train", x_train_pca, y_train, i_train),
        ("validation", x_val_pca, y_val, i_val),
        ("test", x_test_pca, y_test, i_test),
    ):
        saved = torch.load(output_dir / f"{split}_pca.pt", map_location="cpu", weights_only=True)
        assert tuple(saved["features"].shape) == tuple(expected_x.shape)
        assert torch.equal(saved["labels"], torch.from_numpy(expected_y.copy()))
        if expected_i is not None:
            assert torch.equal(saved["indices"], expected_i)
    saved_model = torch.load(output_dir / "pca_model.pt", map_location="cpu", weights_only=True)
    assert saved_model["n_components"] == pca.n_components_
    assert saved_model["fit_split"] == "train"

    print("\nSaved and reloaded successfully:")
    for name in ("train_pca.pt", "validation_pca.pt", "test_pca.pt", "pca_model.pt", "pca_summary.json"):
        print(f"  {name}")
    print(f"\nSEED {SEED} PCA COMPLETE — OUTPUT VALIDATION PASSED")


if __name__ == "__main__":
    main()
