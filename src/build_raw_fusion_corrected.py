"""Build 8192-D raw concatenated FER+ features with strict alignment checks."""
from pathlib import Path
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name.lower() == "src":
    PROJECT_ROOT = SCRIPT_DIR.parent
elif (SCRIPT_DIR / "generated").is_dir() or (SCRIPT_DIR / ".git").exists() or (SCRIPT_DIR / "README.md").is_file():
    PROJECT_ROOT = SCRIPT_DIR
else:
    PROJECT_ROOT = SCRIPT_DIR

FEATURE_DIR = PROJECT_ROOT / "features"
OUT_DIR = FEATURE_DIR / "raw_fusion"
MODELS = ("resnet50", "vgg16", "inception_v3")
SPLITS = {"train": 26040, "validation": 3316, "test": 3285}
DIMS = {"resnet50": 2048, "vgg16": 4096, "inception_v3": 2048}
EXPECTED_DIM = sum(DIMS.values())
NUM_CLASSES = 8


def _load_model_split(model_name: str, split: str):
    path = FEATURE_DIR / f"{model_name}_{split}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature file: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a dictionary payload")
    required = {"features", "labels", "indices"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")

    X = torch.as_tensor(data["features"]).detach().cpu().float().contiguous()
    y = torch.as_tensor(data["labels"]).detach().cpu().long().reshape(-1).contiguous()
    idx = torch.as_tensor(data["indices"]).detach().cpu().long().reshape(-1).contiguous()
    expected_n = SPLITS[split]
    expected_d = DIMS[model_name]

    if X.ndim != 2 or tuple(X.shape) != (expected_n, expected_d):
        raise ValueError(f"{path}: expected features {(expected_n, expected_d)}, got {tuple(X.shape)}")
    if len(y) != expected_n or len(idx) != expected_n:
        raise ValueError(f"{path}: expected {expected_n} labels/indices, got {len(y)}/{len(idx)}")
    if not torch.isfinite(X).all():
        raise ValueError(f"{path}: features contain NaN or Inf")
    if not torch.equal(torch.sort(idx).values, torch.arange(expected_n, dtype=torch.long)):
        raise ValueError(f"{path}: indices must be a permutation of 0..{expected_n - 1}")
    if not torch.isin(y, torch.arange(NUM_CLASSES)).all():
        raise ValueError(f"{path}: labels must be IDs 0..{NUM_CLASSES - 1}")
    if set(torch.unique(y).tolist()) != set(range(NUM_CLASSES)):
        raise ValueError(f"{path}: all eight classes must be represented")

    # The extractor saves features/labels/indices in dataframe-index order.
    return X, y, idx


def load_split(split: str):
    blocks, reference_labels, reference_indices = [], None, None
    for model_name in MODELS:
        X, y, idx = _load_model_split(model_name, split)
        print(f"{model_name:15s}: {tuple(X.shape)}")
        if reference_labels is None:
            reference_labels, reference_indices = y, idx
        else:
            if not torch.equal(reference_indices, idx):
                raise RuntimeError(f"Index/order mismatch for {model_name} in {split} split")
            if not torch.equal(reference_labels, y):
                raise RuntimeError(f"Label mismatch for {model_name} in {split} split")
        blocks.append(X)

    fused = torch.cat(blocks, dim=1).contiguous()
    if tuple(fused.shape) != (SPLITS[split], EXPECTED_DIM):
        raise RuntimeError(f"Unexpected fused shape for {split}: {tuple(fused.shape)}")
    if not torch.isfinite(fused).all():
        raise RuntimeError(f"Fused {split} features contain NaN or Inf")
    print(f"FUSED {split:10s}: {tuple(fused.shape)}")
    return fused, reference_labels.clone(), reference_indices.clone()


def main():
    print("=" * 70)
    print("RAW MULTI-BACKBONE FEATURE FUSION — VALIDATED CONCATENATION")
    print("Project root:", PROJECT_ROOT)
    print("Expected dimension:", EXPECTED_DIM)
    print("=" * 70)

    # Validate all inputs before creating any output files.
    loaded = {split: load_split(split) for split in SPLITS}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = [OUT_DIR / f"raw_fused_{split}.pt" for split in SPLITS]
    existing = [str(p) for p in output_paths if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing raw-fusion artifacts:\n" + "\n".join(existing))

    for split, (features, labels, indices) in loaded.items():
        output = OUT_DIR / f"raw_fused_{split}.pt"
        payload = {
            "features": features,
            "labels": labels,
            "indices": indices,
            "models": list(MODELS),
            "fusion": "concatenation",
            "dimension": int(features.shape[1]),
            "split": split,
        }
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(output)
        print("Saved:", output)

    print("\nRAW FUSION COMPLETE — all three splits validated and saved.")


if __name__ == "__main__":
    main()
