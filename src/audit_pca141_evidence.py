"""Audit PCA-141 result summaries against raw run artifacts.

Run from the repository root after setting FER_DATA_DIR to the external
FER+ data directory. This script does not retrain models or modify results.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fer_paths import get_data_root, get_repo_root

SEEDS = (42, 123, 2024)
VARIANTS = ("A1_projection", "A2_attention", "A3_adaptive", "A4_full")
CSV_VARIANTS = {
    "A1_projection": "A1",
    "A2_attention": "A2",
    "A3_adaptive": "A3",
    "A4_full": "A4",
}
PCA_DIM = 141
TOL = 5e-6


def close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=TOL)


def load_csv(path: Path) -> dict[tuple[int, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        key = (int(row["seed"]), row["variant"])
        if key in result:
            raise AssertionError(f"Duplicate CSV row: {key}")
        result[key] = row
    return result


def check_run(data_root: Path, seed: int, variant: str) -> dict:
    run_dir = (
        data_root / "results" / f"controlled_ablation_common_pca_seed{seed}"
        / variant / f"pca_{PCA_DIM}"
    )
    required = (
        "final_results.json",
        "best_validation_config.json",
        "validation_grid.json",
        "test_predictions.csv",
        "test_confusion_matrix.csv",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing {', '.join(missing)}")

    final = json.loads((run_dir / "final_results.json").read_text(encoding="utf-8"))
    selection = json.loads(
        (run_dir / "best_validation_config.json").read_text(encoding="utf-8")
    )
    grid = json.loads((run_dir / "validation_grid.json").read_text(encoding="utf-8"))

    assert final["seed"] == seed, (run_dir, "seed mismatch")
    assert final["variant"] == variant, (run_dir, "variant mismatch")
    assert final["fixed_pca_dimension"] == PCA_DIM, (run_dir, "PCA dimension mismatch")
    assert final["pca_fit_on"] == "TRAIN ONLY", (run_dir, "PCA fit scope mismatch")
    assert final["test_used_for_selection"] is False, (run_dir, "test selection flag")
    assert selection["test_used_for_selection"] is False, (run_dir, "selection flag")
    assert selection["selection_metric"] == "validation_macro_f1"

    if len(grid) != 8:
        raise AssertionError(f"{run_dir}: expected 8 validation configurations, found {len(grid)}")
    configuration_indices = [item["configuration_index"] for item in grid]
    if len(set(configuration_indices)) != len(configuration_indices):
        raise AssertionError(f"{run_dir}: duplicate validation configuration indices")

    best = final["best_configuration"]
    assert best == selection["best_configuration"], (run_dir, "best config mismatch")
    best_grid = max(grid, key=lambda item: item["validation_macro_f1"])
    assert best["configuration_index"] == best_grid["configuration_index"], (
        run_dir, "selected config is not validation Macro-F1 maximum"
    )
    assert close(best["validation_macro_f1"], best_grid["validation_macro_f1"]), (
        run_dir, "selected validation Macro-F1 mismatch"
    )

    pred = np.genfromtxt(
        run_dir / "test_predictions.csv", delimiter=",", skip_header=1, dtype=int
    )
    if pred.ndim != 2 or pred.shape[1] != 2:
        raise AssertionError(f"{run_dir}: malformed test_predictions.csv")
    if pred.shape[0] != 3285:
        raise AssertionError(
            f"{run_dir}: expected 3285 held-out test predictions, found {pred.shape[0]}"
        )
    y_true, y_pred = pred[:, 0], pred[:, 1]
    if not (
        np.all((0 <= y_true) & (y_true < 8))
        and np.all((0 <= y_pred) & (y_pred < 8))
    ):
        raise AssertionError(f"{run_dir}: predictions contain labels outside 0..7")
    cm_saved = np.genfromtxt(
        run_dir / "test_confusion_matrix.csv", delimiter=",", skip_header=1, dtype=int
    )
    cm_calc = confusion_matrix(y_true, y_pred, labels=np.arange(8))
    assert cm_saved.shape == (8, 8), (run_dir, "confusion matrix shape")
    assert np.array_equal(cm_saved, cm_calc), (run_dir, "confusion matrix != predictions")

    calculated = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    for metric, value in calculated.items():
        if not close(value, final["test_metrics"][metric]):
            raise AssertionError(
                f"{run_dir}: {metric} from predictions={value:.10f}, "
                f"final_results={final['test_metrics'][metric]:.10f}"
            )

    return final


def main() -> int:
    repo_root = get_repo_root(__file__)
    data_root = get_data_root(__file__)
    csv_path = repo_root / "results" / "pca141_three_seed_per_seed_metrics.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Committed metrics CSV not found: {csv_path}")
    csv_rows = load_csv(csv_path)
    expected_keys = {
        (seed, CSV_VARIANTS[variant]) for seed in SEEDS for variant in VARIANTS
    }
    if set(csv_rows) != expected_keys:
        raise AssertionError(
            f"CSV must contain exactly 12 expected rows; found {len(csv_rows)}"
        )

    checked = 0
    errors = []
    for seed in SEEDS:
        summary_path = (
            data_root / "results" / f"controlled_ablation_common_pca_seed{seed}"
            / "controlled_ablation_common_pca_summary.json"
        )
        if not summary_path.is_file():
            errors.append(f"Missing seed summary: {summary_path}")
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["seed"] == seed
        assert summary["test_used_for_selection"] is False
        summary_records = {
            (item["variant"], item["fixed_pca_dimension"]): item
            for item in summary["results"]
        }

        for variant in VARIANTS:
            try:
                final = check_run(data_root, seed, variant)
                summary_item = summary_records[(variant, PCA_DIM)]
                assert summary_item["test_metrics"] == final["test_metrics"]
                row = csv_rows[(seed, CSV_VARIANTS[variant])]
                mapping = {
                    "test_accuracy": "accuracy",
                    "test_macro_f1": "macro_f1",
                    "test_balanced_accuracy": "balanced_accuracy",
                }
                for csv_field, metric in mapping.items():
                    if not close(row[csv_field], final["test_metrics"][metric]):
                        raise AssertionError(
                            f"CSV mismatch {csv_field}: {row[csv_field]} vs "
                            f"{final['test_metrics'][metric]}"
                        )
                if not close(
                    row["validation_macro_f1"],
                    final["best_configuration"]["validation_macro_f1"],
                ):
                    raise AssertionError("CSV validation Macro-F1 mismatch")
                if not close(
                    row["pca_explained_variance"],
                    final["pca_cumulative_explained_variance"],
                ):
                    raise AssertionError("CSV PCA explained variance mismatch")
                checked += 1
                print(f"PASS seed={seed} variant={variant} PCA={PCA_DIM}")
            except Exception as exc:
                errors.append(f"FAIL seed={seed} variant={variant}: {exc}")

    print(f"\nVerified records: {checked}/12")
    if errors:
        print("\nAUDIT ERRORS:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("AUDIT PASSED: CSV, final JSON, validation selection, predictions, and confusion matrices agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
