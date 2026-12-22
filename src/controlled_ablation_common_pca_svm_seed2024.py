"""
Matched-dimensional PCA + RBF-SVM controlled ablation for FER+.

Inputs:
features/controlled_ablation_matched_seed42/
    A1_projection/{train_fused.pt,validation_fused.pt,test_fused.pt}
    A2_attention/{...}
    A3_adaptive/{...}
    A4_full/{...}

Protocol:
- PCA is fitted on TRAIN features only.
- The same fixed PCA dimensions (64, 128, 141) are evaluated for every variant.
- Validation Macro-F1 selects one of the same 8 RBF-SVM configurations.
- The test split is evaluated only after configuration selection.
- Original features/checkpoints are never modified.

Run from the FERPlus project folder with the intended Python environment.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC


SEED = 2024


def resolve_project_root(seed: int) -> Path:
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir,
        script_dir.parent,
        script_dir.parent / "datasets" / "FERPlus",
        Path.cwd(),
        Path.cwd() / "datasets" / "FERPlus",
    ]
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        expected_features = candidate / "features" / f"controlled_ablation_matched_seed{seed}"
        if expected_features.is_dir():
            return candidate
    checked = "\n".join(
        str((candidate.resolve() / "features" / f"controlled_ablation_matched_seed{seed}"))
        for candidate in candidates
    )
    raise FileNotFoundError(
        "Could not locate the FERPlus project root. Expected matched-feature folder in one of:\n"
        + checked
        + "\nRun this script from the FERPlus project folder or keep its features/ directory beside it."
    )


BASE_DIR = resolve_project_root(SEED)
FEATURE_ROOT = BASE_DIR / "features" / f"controlled_ablation_matched_seed{SEED}"
OUTPUT_ROOT = BASE_DIR / "results" / f"controlled_ablation_common_pca_seed{SEED}"

VARIANTS = [
    "A1_projection",
    "A2_attention",
    "A3_adaptive",
    "A4_full",
]

# Same dimensions for every ablation variant; 141 also matches the
# approximate dimensionality of the earlier V2 95%-variance representation.
PCA_DIMENSIONS = [64, 128, 141]

SVM_CONFIGS = [
    {"C": 1.0, "gamma": "scale", "class_weight": None},
    {"C": 1.0, "gamma": 0.001, "class_weight": None},
    {"C": 10.0, "gamma": "scale", "class_weight": None},
    {"C": 10.0, "gamma": 0.001, "class_weight": None},
    {"C": 1.0, "gamma": "scale", "class_weight": "balanced"},
    {"C": 1.0, "gamma": 0.001, "class_weight": "balanced"},
    {"C": 10.0, "gamma": "scale", "class_weight": "balanced"},
    {"C": 10.0, "gamma": 0.001, "class_weight": "balanced"},
]

CLASS_NAMES = [
    "anger", "contempt", "disgust", "fear",
    "happiness", "neutral", "sadness", "surprise",
]


def load_feature_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required feature file not found: {path}")

    obj = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(obj, dict) or "features" not in obj or "labels" not in obj:
        raise ValueError(
            f"{path} must contain a dictionary with 'features' and 'labels'. "
            f"Found: {type(obj)}"
        )

    x = obj["features"]
    y = obj["labels"]

    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    if torch.is_tensor(y):
        y = y.detach().cpu().numpy()

    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)

    if x.ndim != 2:
        raise ValueError(f"Expected 2-D features in {path}; got {x.shape}")
    if len(x) != len(y):
        raise ValueError(
            f"Feature/label count mismatch in {path}: {len(x)} vs {len(y)}"
        )
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite feature values detected in {path}")

    return x, y


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
    }


def validate_splits(y_train, y_val, y_test, variant):
    # All splits must use the same eight-class label encoding.
    expected = set(range(len(CLASS_NAMES)))
    for split_name, labels in [
        ("train", y_train), ("validation", y_val), ("test", y_test)
    ]:
        observed = set(np.unique(labels).tolist())
        if not observed.issubset(expected):
            raise ValueError(
                f"{variant}: unexpected labels in {split_name}: {sorted(observed)}"
            )
    if not set(np.unique(y_train).tolist()) == expected:
        raise ValueError(
            f"{variant}: training split does not contain all 8 encoded classes."
        )


def run_one_configuration(
    variant, pca_dim, x_train, y_train, x_val, y_val, x_test, y_test
):
    run_dir = OUTPUT_ROOT / variant / f"pca_{pca_dim}"
    run_dir.mkdir(parents=True, exist_ok=False)

    print("\n" + "=" * 88)
    print(f"{variant} | FIXED PCA DIMENSION = {pca_dim}")
    print("=" * 88)

    if pca_dim > min(x_train.shape[0], x_train.shape[1]):
        raise ValueError(
            f"PCA dimension {pca_dim} is invalid for train shape {x_train.shape}"
        )

    # Fit PCA on training features only.
    start = time.perf_counter()
    pca = PCA(n_components=pca_dim, svd_solver="full")
    z_train = pca.fit_transform(x_train)
    z_val = pca.transform(x_val)
    z_test = pca.transform(x_test)
    pca_seconds = time.perf_counter() - start
    explained = float(pca.explained_variance_ratio_.sum())

    print(
        f"PCA fitted on TRAIN only: {x_train.shape[1]} -> {pca_dim} dims; "
        f"cumulative variance={explained * 100:.4f}%; "
        f"time={pca_seconds:.2f}s"
    )

    # Save PCA-transformed matrices for reproducibility.
    np.savez_compressed(
        run_dir / "pca_features.npz",
        train_features=z_train,
        train_labels=y_train,
        validation_features=z_val,
        validation_labels=y_val,
        test_features=z_test,
        test_labels=y_test,
    )
    joblib.dump(pca, run_dir / "pca_transform.joblib")

    grid_rows = []
    best_model = None
    best_row = None

    for index, config in enumerate(SVM_CONFIGS, start=1):
        print(
            f"SVM {index}/{len(SVM_CONFIGS)}: "
            f"C={config['C']}, gamma={config['gamma']}, "
            f"class_weight={config['class_weight']}"
        )

        model = SVC(
            kernel="rbf",
            C=config["C"],
            gamma=config["gamma"],
            class_weight=config["class_weight"],
            cache_size=6000,
            probability=False,
            random_state=SEED,
        )

        start = time.perf_counter()
        model.fit(z_train, y_train)
        fit_seconds = time.perf_counter() - start

        validation_predictions = model.predict(z_val)
        validation_metrics = calculate_metrics(y_val, validation_predictions)

        row = {
            "configuration_index": index,
            **config,
            "fit_time_seconds": float(fit_seconds),
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
        }
        grid_rows.append(row)

        print(
            f"  Validation Macro-F1={validation_metrics['macro_f1']:.6f}; "
            f"Accuracy={validation_metrics['accuracy']:.6f}; "
            f"fit={fit_seconds:.2f}s"
        )

        # Selection uses validation Macro-F1 only.
        if (
            best_row is None
            or validation_metrics["macro_f1"] > best_row["validation_macro_f1"]
        ):
            best_model = model
            best_row = {
                **config,
                "configuration_index": index,
                "validation_macro_f1": validation_metrics["macro_f1"],
            }

    # Test is evaluated only after the best configuration is fixed.
    test_predictions = best_model.predict(z_test)
    test_metrics = calculate_metrics(y_test, test_predictions)
    cm = confusion_matrix(y_test, test_predictions, labels=np.arange(8))

    joblib.dump(best_model, run_dir / "best_rbf_svm.joblib")
    with open(run_dir / "validation_grid.json", "w", encoding="utf-8") as f:
        json.dump(grid_rows, f, indent=2)
    with open(run_dir / "best_validation_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_metric": "validation_macro_f1",
                "best_configuration": best_row,
                "test_used_for_selection": False,
            },
            f,
            indent=2,
        )

    np.savetxt(
        run_dir / "test_confusion_matrix.csv",
        cm,
        delimiter=",",
        fmt="%d",
        header=",".join(CLASS_NAMES),
        comments="",
    )
    np.savetxt(
        run_dir / "test_predictions.csv",
        np.column_stack((y_test, test_predictions)),
        delimiter=",",
        fmt="%d",
        header="true_label,predicted_label",
        comments="",
    )

    result = {
        "variant": variant,
        "seed": SEED,
        "original_feature_dimension": int(x_train.shape[1]),
        "fixed_pca_dimension": int(pca_dim),
        "pca_cumulative_explained_variance": explained,
        "pca_fit_on": "TRAIN ONLY",
        "pca_fit_time_seconds": float(pca_seconds),
        "best_configuration": best_row,
        "test_used_for_selection": False,
        "test_metrics": test_metrics,
        "output_directory": str(run_dir),
    }

    with open(run_dir / "final_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"FINAL TEST: Accuracy={test_metrics['accuracy']:.6f}; "
        f"Macro-F1={test_metrics['macro_f1']:.6f}; "
        f"Balanced Accuracy={test_metrics['balanced_accuracy']:.6f}"
    )
    return result


def main():
    print("=" * 88)
    print("MATCHED-DIMENSION CONTROLLED ABLATION — PCA + RBF-SVM")
    print("PCA TRAIN ONLY | FIXED DIMS 64/128/141 | 8 CONFIGS")
    print("SELECT BY VALIDATION MACRO-F1 | TEST USED ONLY FOR FINAL EVALUATION")
    print("=" * 88)
    print(f"Seed: {SEED}")
    print(f"Feature root: {FEATURE_ROOT}")
    print(f"Output root : {OUTPUT_ROOT}")
    print(f"Planned SVM fits: {len(VARIANTS) * len(PCA_DIMENSIONS) * len(SVM_CONFIGS)}")

    if not FEATURE_ROOT.exists():
        raise FileNotFoundError(
            f"Matched feature directory not found: {FEATURE_ROOT}\n"
            "Check that controlled_ablation_v2_matched.py completed successfully."
        )
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_ROOT}\n"
            "To protect previous results, this script will not overwrite it. "
            "Rename/archive that directory before intentionally rerunning."
        )

    # Load and validate all variants before creating the output directory.
    loaded = {}
    reference_labels = None
    reference_shapes = None

    for variant in VARIANTS:
        variant_dir = FEATURE_ROOT / variant
        x_train, y_train = load_feature_file(variant_dir / "train_fused.pt")
        x_val, y_val = load_feature_file(variant_dir / "validation_fused.pt")
        x_test, y_test = load_feature_file(variant_dir / "test_fused.pt")

        if not (x_train.shape[1] == x_val.shape[1] == x_test.shape[1] == 512):
            raise ValueError(
                f"{variant}: expected 512-D train/val/test features; got "
                f"{x_train.shape}, {x_val.shape}, {x_test.shape}"
            )

        validate_splits(y_train, y_val, y_test, variant)

        expected_counts = {"train": 26040, "validation": 3316, "test": 3285}
        actual_counts = {
            "train": len(y_train),
            "validation": len(y_val),
            "test": len(y_test),
        }
        if actual_counts != expected_counts:
            raise ValueError(
                f"{variant}: frozen FER+ split counts mismatch. "
                f"Expected {expected_counts}, got {actual_counts}."
            )
        for split_name, labels in [
            ("train", y_train), ("validation", y_val), ("test", y_test)
        ]:
            observed = set(np.unique(labels).tolist())
            expected_classes = set(range(len(CLASS_NAMES)))
            if observed != expected_classes:
                raise ValueError(
                    f"{variant}: {split_name} must contain all 8 encoded classes; "
                    f"found {sorted(observed)}."
                )

        if reference_labels is None:
            reference_labels = (y_train.copy(), y_val.copy(), y_test.copy())
            reference_shapes = (x_train.shape[0], x_val.shape[0], x_test.shape[0])
        else:
            if not (
                np.array_equal(y_train, reference_labels[0])
                and np.array_equal(y_val, reference_labels[1])
                and np.array_equal(y_test, reference_labels[2])
            ):
                raise ValueError(
                    f"{variant}: labels/order do not match the other variants."
                )
            if (
                x_train.shape[0], x_val.shape[0], x_test.shape[0]
            ) != reference_shapes:
                raise ValueError(
                    f"{variant}: sample counts differ from other variants."
                )

        loaded[variant] = (x_train, y_train, x_val, y_val, x_test, y_test)
        print(
            f"Loaded {variant}: train={x_train.shape}, "
            f"val={x_val.shape}, test={x_test.shape}; alignment checks passed."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)

    all_results = []
    for variant in VARIANTS:
        x_train, y_train, x_val, y_val, x_test, y_test = loaded[variant]
        for pca_dim in PCA_DIMENSIONS:
            result = run_one_configuration(
                variant,
                pca_dim,
                x_train,
                y_train,
                x_val,
                y_val,
                x_test,
                y_test,
            )
            all_results.append(result)

    summary = {
        "experiment": "matched_dimension_controlled_ablation_pca_rbf_svm",
        "seed": SEED,
        "variants": VARIANTS,
        "fixed_pca_dimensions": PCA_DIMENSIONS,
        "pca_fit": "TRAIN ONLY",
        "svm_kernel": "RBF",
        "svm_configurations": SVM_CONFIGS,
        "selection_metric": "validation_macro_f1",
        "test_used_for_selection": False,
        "class_names_by_label": {str(i): name for i, name in enumerate(CLASS_NAMES)},
        "split_sample_counts": {"train": 26040, "validation": 3316, "test": 3285},
        "results": all_results,
    }

    summary_path = OUTPUT_ROOT / "controlled_ablation_common_pca_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 110)
    print(
        f"{'Variant':<18} {'PCA':>5} {'Val Macro-F1':>14} "
        f"{'Test Acc':>11} {'Test Macro-F1':>15} {'Balanced Acc':>14}"
    )
    print("-" * 110)
    for result in all_results:
        metrics = result["test_metrics"]
        print(
            f"{result['variant']:<18} "
            f"{result['fixed_pca_dimension']:>5} "
            f"{result['best_configuration']['validation_macro_f1']:>14.4f} "
            f"{metrics['accuracy']:>11.4f} "
            f"{metrics['macro_f1']:>15.4f} "
            f"{metrics['balanced_accuracy']:>14.4f}"
        )

    print("=" * 110)
    print(f"Completed. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
