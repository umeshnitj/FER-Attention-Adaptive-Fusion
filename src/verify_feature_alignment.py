from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from fer_paths import get_data_root, get_feature_dir

DATA_ROOT = get_data_root(__file__)
FEATURES = get_feature_dir(__file__)
MODELS = {"resnet50": 2048, "vgg16": 4096, "inception_v3": 2048}
SPLIT_COUNTS = {"train": 26040, "validation": 3316, "test": 3285}
REQUIRED_METADATA_COLUMNS = {"image_name", "label"}


def as_numpy(value, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value)
    except Exception as exc:
        raise ValueError(f"{name} cannot be converted to an array: {exc}") from exc


def fail(message):
    print(f"ERROR: {message}")
    return False


def main():
    print("=" * 72)
    print("MULTI-BACKBONE FEATURE ALIGNMENT CHECK (STRICT)")
    print("=" * 72)
    all_ok = True

    for split, expected_count in SPLIT_COUNTS.items():
        print(f"\n{'-' * 72}\n{split.upper()}\n{'-' * 72}")
        loaded = {}

        for model, expected_dim in MODELS.items():
            feature_file = FEATURES / f"{model}_{split}.pt"
            metadata_file = FEATURES / f"{model}_{split}_metadata.csv"
            if not feature_file.is_file():
                all_ok = fail(f"Missing feature file: {feature_file}") and all_ok
                continue
            if not metadata_file.is_file():
                all_ok = fail(f"Missing metadata file: {metadata_file}") and all_ok
                continue
            try:
                data = torch.load(feature_file, map_location="cpu", weights_only=False)
                if not isinstance(data, dict):
                    raise ValueError("checkpoint must be a dictionary")
                missing_keys = {"features", "labels", "indices"} - set(data)
                if missing_keys:
                    raise ValueError(f"checkpoint missing keys: {sorted(missing_keys)}")
                features = as_numpy(data["features"], f"{model}/{split} features")
                labels = as_numpy(data["labels"], f"{model}/{split} labels").reshape(-1)
                indices = as_numpy(data["indices"], f"{model}/{split} indices").reshape(-1)
                metadata = pd.read_csv(metadata_file)
                missing_cols = REQUIRED_METADATA_COLUMNS - set(metadata.columns)
                if missing_cols:
                    raise ValueError(f"metadata missing columns: {sorted(missing_cols)}")
                names = metadata["image_name"].astype("string").fillna("").str.strip().to_numpy()
                meta_labels = pd.to_numeric(metadata["label"], errors="coerce").to_numpy()
                if features.ndim != 2 or features.shape[1] != expected_dim:
                    raise ValueError(f"expected feature shape (N, {expected_dim}), got {features.shape}")
                if not np.isfinite(features).all():
                    raise ValueError("features contain NaN or Inf")
                if len(features) != expected_count or len(labels) != expected_count or len(indices) != expected_count or len(metadata) != expected_count:
                    raise ValueError(
                        f"row count mismatch; expected {expected_count}, got features={len(features)}, "
                        f"labels={len(labels)}, indices={len(indices)}, metadata={len(metadata)}"
                    )
                if not np.isfinite(labels).all() or not np.isfinite(indices).all() or not np.isfinite(meta_labels).all():
                    raise ValueError("labels/indices/metadata labels contain non-finite or non-numeric values")
                if np.isnan(meta_labels).any():
                    raise ValueError("metadata labels contain missing/non-numeric values")
                if np.any(names == ""):
                    raise ValueError("metadata contains blank image_name values")
                if len(np.unique(names)) != len(names):
                    raise ValueError("metadata contains duplicate image_name values within this split")
                if not np.array_equal(labels, meta_labels):
                    raise ValueError("feature checkpoint labels do not match its metadata CSV")
                if not np.isin(labels, np.arange(8)).all():
                    raise ValueError("labels are outside expected FER+ class IDs 0..7")
                loaded[model] = {"features": features, "labels": labels, "indices": indices, "names": names}
                print(f"{model:15s} features={features.shape} metadata={len(metadata)} | PASS")
            except Exception as exc:
                all_ok = fail(f"{model}/{split}: {exc}") and all_ok

        if len(loaded) != len(MODELS):
            all_ok = False
            continue

        reference = loaded["resnet50"]
        for model in list(MODELS)[1:]:
            current = loaded[model]
            for key, label in (("indices", "sample-index"), ("labels", "label"), ("names", "image-name")):
                if not np.array_equal(reference[key], current[key]):
                    all_ok = fail(f"{split}: {label} ordering mismatch: resnet50 vs {model}") and all_ok
            print(f"Alignment resnet50 vs {model}: " + ("PASS" if all(np.array_equal(reference[k], current[k]) for k in ("indices", "labels", "names")) else "FAIL"))

        frozen_csv = DATA_ROOT / f"{split}_metadata.csv"
        if not frozen_csv.is_file():
            all_ok = fail(f"Missing frozen split metadata: {frozen_csv}") and all_ok
            continue
        try:
            frozen = pd.read_csv(frozen_csv)
            missing_cols = REQUIRED_METADATA_COLUMNS - set(frozen.columns)
            if missing_cols:
                raise ValueError(f"frozen metadata missing columns: {sorted(missing_cols)}")
            frozen_names = frozen["image_name"].astype("string").fillna("").str.strip().to_numpy()
            frozen_labels = pd.to_numeric(frozen["label"], errors="coerce").to_numpy()
            if len(frozen) != expected_count:
                raise ValueError(f"expected {expected_count} frozen rows, got {len(frozen)}")
            if np.isnan(frozen_labels).any():
                raise ValueError("frozen metadata has missing/non-numeric labels")
            if not np.array_equal(reference["names"], frozen_names):
                raise ValueError("extracted image-name ordering does not match frozen metadata")
            if not np.array_equal(reference["labels"], frozen_labels):
                raise ValueError("extracted labels do not match frozen metadata")
            print("Frozen metadata alignment: PASS")
        except Exception as exc:
            all_ok = fail(f"{split} frozen metadata: {exc}") and all_ok

    print("\n" + "=" * 72)
    print("RESULT: PASS" if all_ok else "RESULT: FAIL")
    if all_ok:
        print("All backbone features, labels, indices and filenames align with frozen splits.")
    else:
        print("One or more checks failed. Do not proceed to fusion until resolved.")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
