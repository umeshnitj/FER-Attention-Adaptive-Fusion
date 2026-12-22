import os
from pathlib import Path
import json
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

# Keep warnings visible; do not suppress diagnostics globally.


# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
BASE_DIR = str(PROJECT_ROOT)

PCA_DIR = os.path.join(
    BASE_DIR,
    "features",
    "pca_raw_fusion"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "rbf_svm_baseline"
)

# Refuse to overwrite previous experiment artifacts.
if os.path.exists(RESULT_DIR) and any(Path(RESULT_DIR).iterdir()):
    raise FileExistsError(
        f"Refusing to overwrite non-empty result directory: {RESULT_DIR}. "
        "Archive it or choose a fresh output directory before running."
    )
os.makedirs(RESULT_DIR, exist_ok=True)


TRAIN_FILE = os.path.join(PCA_DIR, "train_pca.npz")
VAL_FILE = os.path.join(PCA_DIR, "validation_pca.npz")
TEST_FILE = os.path.join(PCA_DIR, "test_pca.npz")


CLASS_NAMES = [
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise"
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_pca_data(path, split_name):
    print(f"\nLoading {split_name} data...")
    
    data = np.load(path)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    print(f"{split_name} X shape : {X.shape}")
    print(f"{split_name} y shape : {y.shape}")
    expected = {"TRAIN": 26040, "VALIDATION": 3316, "TEST": 3285}[split_name]
    if X.ndim != 2:
        raise ValueError(f"{split_name}: expected a 2-D feature matrix, got {X.shape}")
    if len(X) != len(y) or len(y) != expected:
        raise ValueError(f"{split_name}: expected {expected} aligned rows, got X={len(X)}, y={len(y)}")
    if not np.isfinite(X).all():
        raise ValueError(f"{split_name}: features contain NaN or Inf")
    if not np.isin(y, np.arange(len(CLASS_NAMES))).all():
        raise ValueError(f"{split_name}: labels must be IDs 0..7")
    if set(np.unique(y)) != set(range(len(CLASS_NAMES))):
        raise ValueError(f"{split_name}: all eight classes must be represented")
    return X, y


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_weighted": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        )
    }


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=4
        )


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("RBF-SVM BASELINE — RAW MULTI-BACKBONE FUSION + PCA")
print("=" * 75)

print("\nProtocol:")
print("  ResNet50 + VGG16 + InceptionV3")
print("        ↓")
print("  Raw Feature Concatenation")
print("        ↓")
print("  PCA — 95% variance")
print("        ↓")
print("  RBF-SVM")
print("        ↓")
print("  Validation-based model selection")
print("        ↓")
print("  Final untouched test evaluation")

print("\nPCA protocol:")
print("  PCA fitted on TRAIN ONLY")

print("\nTest protocol:")
print("  TEST is NOT used for hyperparameter selection")


# ============================================================
# LOAD DATA
# ============================================================

X_train, y_train = load_pca_data(
    TRAIN_FILE,
    "TRAIN"
)

X_val, y_val = load_pca_data(
    VAL_FILE,
    "VALIDATION"
)

X_test, y_test = load_pca_data(
    TEST_FILE,
    "TEST"
)


# ============================================================
# BASIC DATA CHECKS
# ============================================================

print("\n" + "=" * 75)
print("DATA VALIDATION")
print("=" * 75)

assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1], \
    "Feature dimensions do not match."

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert len(X_test) == len(y_test)
assert X_train.shape[1] > 0
assert X_train.shape[1] == 686, f"Expected locked raw-fusion PCA dimension 686, got {X_train.shape[1]}"

print(f"Feature dimension : {X_train.shape[1]}")
print(f"Training samples  : {len(y_train)}")
print(f"Validation samples: {len(y_val)}")
print(f"Test samples      : {len(y_test)}")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nTraining class distribution:")

train_counts = np.bincount(
    y_train,
    minlength=len(CLASS_NAMES)
)

for idx, name in enumerate(CLASS_NAMES):
    print(
        f"  {idx} - {name:<12}: "
        f"{train_counts[idx]}"
    )


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

# Controlled grid.
#
# We intentionally keep this small because RBF-SVM on
# 26,040 samples × 686 dimensions can be computationally heavy.

C_VALUES = [
    1.0,
    10.0
]

GAMMA_VALUES = [
    "scale",
    0.001
]

CLASS_WEIGHTS = [
    None,
    "balanced"
]


experiments = []

experiment_id = 0


# ============================================================
# VALIDATION TUNING
# ============================================================

print("\n" + "=" * 75)
print("VALIDATION-BASED RBF-SVM TUNING")
print("=" * 75)

print("\nImportant:")
print("  Hyperparameters are selected using VALIDATION only.")
print("  TEST data remains untouched.")


for class_weight in CLASS_WEIGHTS:

    for C in C_VALUES:

        for gamma in GAMMA_VALUES:

            experiment_id += 1

            print("\n" + "-" * 75)

            print(
                f"Experiment {experiment_id}"
            )

            print(
                f"C            : {C}"
            )

            print(
                f"gamma        : {gamma}"
            )

            print(
                f"class_weight : {class_weight}"
            )

            start_time = time.time()

            # ------------------------------------------------
            # Create SVM
            # ------------------------------------------------

            svm = SVC(
                kernel="rbf",
                C=C,
                gamma=gamma,
                class_weight=class_weight,
                cache_size=6000,
                probability=False,
                random_state=42
            )

            print("\nFitting SVM on TRAIN...")

            svm.fit(
                X_train,
                y_train
            )

            train_time = time.time() - start_time

            print(
                f"Training time: "
                f"{train_time / 60:.2f} minutes"
            )

            # ------------------------------------------------
            # Validation prediction
            # ------------------------------------------------

            print("Predicting VALIDATION...")

            val_start = time.time()

            y_val_pred = svm.predict(
                X_val
            )

            val_time = time.time() - val_start

            metrics = calculate_metrics(
                y_val,
                y_val_pred
            )

            print(
                f"Validation Accuracy        : "
                f"{metrics['accuracy']:.6f}"
            )

            print(
                f"Validation Macro Precision : "
                f"{metrics['precision_macro']:.6f}"
            )

            print(
                f"Validation Macro Recall    : "
                f"{metrics['recall_macro']:.6f}"
            )

            print(
                f"Validation Macro F1        : "
                f"{metrics['f1_macro']:.6f}"
            )

            print(
                f"Validation Weighted F1      : "
                f"{metrics['f1_weighted']:.6f}"
            )

            print(
                f"Validation Balanced Acc.   : "
                f"{metrics['balanced_accuracy']:.6f}"
            )

            experiments.append({

                "experiment_id": experiment_id,

                "kernel": "rbf",

                "C": C,

                "gamma": gamma,

                "class_weight": (
                    "None"
                    if class_weight is None
                    else class_weight
                ),

                "train_samples": len(y_train),

                "validation_samples": len(y_val),

                "feature_dimension": X_train.shape[1],

                "train_time_minutes":
                    train_time / 60.0,

                "validation_time_seconds":
                    val_time,

                **{
                    f"validation_{key}": value
                    for key, value in metrics.items()
                }
            })


# ============================================================
# SAVE ALL VALIDATION RESULTS
# ============================================================

results_df = pd.DataFrame(
    experiments
)

results_csv = os.path.join(
    RESULT_DIR,
    "validation_results.csv"
)

results_df.to_csv(
    results_csv,
    index=False
)

print("\n" + "=" * 75)
print("VALIDATION RESULTS")
print("=" * 75)

display_columns = [
    "experiment_id",
    "C",
    "gamma",
    "class_weight",
    "validation_accuracy",
    "validation_f1_macro",
    "validation_f1_weighted",
    "validation_balanced_accuracy"
]

print(
    results_df[
        display_columns
    ].to_string(index=False)
)


# ============================================================
# SELECT BEST MODEL
# ============================================================

# Primary selection metric:
# Macro F1 because FER+ is strongly imbalanced.
#
# Accuracy is NOT used as the primary selection metric.

best_index = results_df[
    "validation_f1_macro"
].idxmax()

best_row = results_df.loc[
    best_index
]

best_C = float(
    best_row["C"]
)

best_gamma = best_row["gamma"]

best_class_weight = (
    None
    if best_row["class_weight"] == "None"
    else best_row["class_weight"]
)


print("\n" + "=" * 75)
print("BEST VALIDATION CONFIGURATION")
print("=" * 75)

print(
    f"C            : {best_C}"
)

print(
    f"gamma        : {best_gamma}"
)

print(
    f"class_weight : {best_class_weight}"
)

print(
    f"Validation Accuracy       : "
    f"{best_row['validation_accuracy']:.6f}"
)

print(
    f"Validation Macro F1       : "
    f"{best_row['validation_f1_macro']:.6f}"
)

print(
    f"Validation Balanced Acc.  : "
    f"{best_row['validation_balanced_accuracy']:.6f}"
)


# ============================================================
# SAVE BEST CONFIGURATION
# ============================================================

best_config = {

    "kernel": "rbf",

    "random_state": 42,

    "C": best_C,

    "gamma": best_gamma,

    "class_weight": best_class_weight,

    "selection_metric":
        "validation_macro_f1",

    "pca_protocol":
        "PCA fitted on TRAIN ONLY",

    "test_used_for_selection":
        False
}

best_config_path = os.path.join(
    RESULT_DIR,
    "best_validation_config.json"
)

save_json(
    best_config,
    best_config_path
)


# ============================================================
# FINAL MODEL
# ============================================================

print("\n" + "=" * 75)
print("FINAL MODEL — TEST EVALUATION")
print("=" * 75)

print("\nFitting final SVM on TRAIN ONLY...")

final_start = time.time()

final_svm = SVC(
    kernel="rbf",
    C=best_C,
    gamma=best_gamma,
    class_weight=best_class_weight,
    cache_size=6000,
    probability=False,
    random_state=42
)

final_svm.fit(
    X_train,
    y_train
)

final_train_time = (
    time.time() - final_start
)

print(
    f"Final training time: "
    f"{final_train_time / 60:.2f} minutes"
)


# ============================================================
# FINAL TEST PREDICTION
# ============================================================

print("\nPredicting TEST...")

test_start = time.time()

y_test_pred = final_svm.predict(
    X_test
)

test_time = (
    time.time() - test_start
)


# ============================================================
# FINAL TEST METRICS
# ============================================================

test_metrics = calculate_metrics(
    y_test,
    y_test_pred
)


print("\n" + "=" * 75)
print("FINAL TEST RESULTS")
print("=" * 75)

print(
    f"Accuracy           : "
    f"{test_metrics['accuracy']:.6f}"
)

print(
    f"Macro Precision    : "
    f"{test_metrics['precision_macro']:.6f}"
)

print(
    f"Macro Recall       : "
    f"{test_metrics['recall_macro']:.6f}"
)

print(
    f"Macro F1           : "
    f"{test_metrics['f1_macro']:.6f}"
)

print(
    f"Weighted F1        : "
    f"{test_metrics['f1_weighted']:.6f}"
)

print(
    f"Balanced Accuracy  : "
    f"{test_metrics['balanced_accuracy']:.6f}"
)

print(
    f"Test prediction time: "
    f"{test_time:.2f} seconds"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 75)
print("TEST CLASSIFICATION REPORT")
print("=" * 75)

report = classification_report(
    y_test,
    y_test_pred,
    labels=np.arange(len(CLASS_NAMES)),
    target_names=CLASS_NAMES,
    digits=6,
    zero_division=0
)

print(report)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = os.path.join(
    RESULT_DIR,
    "test_classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "RBF-SVM BASELINE — TEST CLASSIFICATION REPORT\n"
    )

    f.write("=" * 70 + "\n\n")

    f.write(
        f"C            : {best_C}\n"
    )

    f.write(
        f"gamma        : {best_gamma}\n"
    )

    f.write(
        f"class_weight : {best_class_weight}\n\n"
    )

    f.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=np.arange(len(CLASS_NAMES))
)

print("\n" + "=" * 75)
print("TEST CONFUSION MATRIX")
print("=" * 75)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

print(cm_df)


cm_path = os.path.join(
    RESULT_DIR,
    "test_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)


# ============================================================
# SAVE FINAL METRICS
# ============================================================

final_results = {

    "model":
        "RBF-SVM",

    "feature_pipeline":
        "ResNet50 + VGG16 + InceptionV3 raw fusion",

    "raw_feature_dimension":
        8192,

    "pca_dimension":
        int(X_train.shape[1]),

    "pca_explained_variance":
        float(json.load(open(os.path.join(PCA_DIR, "pca_summary.json"), encoding="utf-8"))["actual_variance"]),

    "pca_fitted_on":
        "TRAIN ONLY",

    "train_samples":
        int(len(y_train)),

    "validation_samples":
        int(len(y_val)),

    "test_samples":
        int(len(y_test)),

    "kernel":
        "rbf",

    "C":
        best_C,

    "gamma":
        best_gamma,

    "class_weight":
        best_class_weight,

    "selection_metric":
        "validation_macro_f1",

    "test_metrics":
        test_metrics,

    "test_used_for_hyperparameter_selection":
        False,

    "final_model_fitted_on":
        "TRAIN ONLY"
}

final_json_path = os.path.join(
    RESULT_DIR,
    "final_test_results.json"
)

save_json(
    final_results,
    final_json_path
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({

    "true_label":
        y_test,

    "predicted_label":
        y_test_pred,

    "true_class":
        [
            CLASS_NAMES[i]
            for i in y_test
        ],

    "predicted_class":
        [
            CLASS_NAMES[i]
            for i in y_test_pred
        ]
})

predictions_path = os.path.join(
    RESULT_DIR,
    "test_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("RBF-SVM BASELINE COMPLETE")
print("=" * 75)

print("\nSaved files:")

print(
    f"  {results_csv}"
)

print(
    f"  {best_config_path}"
)

print(
    f"  {report_path}"
)

print(
    f"  {cm_path}"
)

print(
    f"  {final_json_path}"
)

print(
    f"  {predictions_path}"
)

print("\nIMPORTANT:")
print("  • PCA fitted on TRAIN ONLY")
print("  • SVM hyperparameters selected using VALIDATION")
print("  • TEST was not used for model selection")
print("  • Final test metrics are reported only once")
print("=" * 75)