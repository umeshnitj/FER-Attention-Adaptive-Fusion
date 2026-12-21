import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from torchvision import transforms
from torchvision.models import (
    resnet50,
    ResNet50_Weights,
    vgg16,
    VGG16_Weights,
    inception_v3,
    Inception_V3_Weights,
)


# ============================================================
# CONFIG
# ============================================================

# Resolve the experiment root whether this script is stored at the repository
# root or under src/. The data layout itself is not silently changed.
SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR / "generated").is_dir():
    BASE = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "generated").is_dir() or SCRIPT_DIR.name.lower() == "src" or (SCRIPT_DIR.parent / "README.md").is_file() or (SCRIPT_DIR.parent / ".git").exists():
    BASE = SCRIPT_DIR.parent
else:
    BASE = SCRIPT_DIR

GENERATED = BASE / "generated"
OUTPUT = BASE / "features"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
NUM_WORKERS = 0

# Conservative for RTX 5050 ~8 GB VRAM
BATCH_SIZE_RESNET = 64
BATCH_SIZE_VGG = 32
BATCH_SIZE_INCEPTION = 24

print("=" * 70)
print("MULTI-BACKBONE FER+ FEATURE EXTRACTION")
print("=" * 70)

print("Project root:", BASE)
print("Device:", DEVICE)
print("NOTE: transforms and feature-layer definitions are preserved from the supplied experiment script.")

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DATASET
# ============================================================

class FERPlusDataset(Dataset):

    def __init__(self, dataframe, image_folder, transform):

        self.df = dataframe.reset_index(drop=True)
        self.image_folder = Path(image_folder)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = self.image_folder / row["image_name"]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        label = int(row["label"])

        return image, label, index


# ============================================================
# TRANSFORMS
# ============================================================

RESNET_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


VGG_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


INCEPTION_TRANSFORM = transforms.Compose([
    transforms.Resize(299),
    transforms.CenterCrop(299),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# FEATURE EXTRACTORS
# ============================================================

class ResNet50Extractor(nn.Module):

    def __init__(self):

        super().__init__()

        model = resnet50(
            weights=ResNet50_Weights.DEFAULT
        )

        self.backbone = nn.Sequential(
            *list(model.children())[:-1]
        )

    def forward(self, x):

        x = self.backbone(x)

        return torch.flatten(x, 1)


class VGG16Extractor(nn.Module):

    def __init__(self):

        super().__init__()

        model = vgg16(
            weights=VGG16_Weights.DEFAULT
        )

        self.features = model.features
        self.avgpool = model.avgpool

        # Keep first 4 classifier layers:
        # 25088 -> 4096 -> 4096 -> 4096
        #
        # We use the first 4096-D representation.
        self.fc1 = model.classifier[0]

    def forward(self, x):

        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.fc1(x)

        return x


class InceptionV3Extractor(nn.Module):

    def __init__(self):

        super().__init__()

        model = inception_v3(
            weights=Inception_V3_Weights.DEFAULT,
            aux_logits=True
        )

        self.model = model

    def forward(self, x):

        model = self.model

        # Official InceptionV3 feature path up to Mixed_7c
        x = model.Conv2d_1a_3x3(x)
        x = model.Conv2d_2a_3x3(x)
        x = model.Conv2d_2b_3x3(x)
        x = model.maxpool1(x)

        x = model.Conv2d_3b_1x1(x)
        x = model.Conv2d_4a_3x3(x)
        x = model.maxpool2(x)

        x = model.Mixed_5b(x)
        x = model.Mixed_5c(x)
        x = model.Mixed_5d(x)

        x = model.Mixed_6a(x)
        x = model.Mixed_6b(x)
        x = model.Mixed_6c(x)
        x = model.Mixed_6d(x)
        x = model.Mixed_6e(x)

        x = model.Mixed_7a(x)
        x = model.Mixed_7b(x)
        x = model.Mixed_7c(x)

        # Global average pooling
        x = model.avgpool(x)

        x = torch.flatten(x, 1)

        return x


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = {

    "resnet50": {
        "model": ResNet50Extractor,
        "transform": RESNET_TRANSFORM,
        "batch_size": BATCH_SIZE_RESNET,
        "expected_dim": 2048,
    },

    "vgg16": {
        "model": VGG16Extractor,
        "transform": VGG_TRANSFORM,
        "batch_size": BATCH_SIZE_VGG,
        "expected_dim": 4096,
    },

    "inception_v3": {
        "model": InceptionV3Extractor,
        "transform": INCEPTION_TRANSFORM,
        "batch_size": BATCH_SIZE_INCEPTION,
        "expected_dim": 2048,
    },
}


# ============================================================
# DATA CONFIGURATION
# ============================================================

SPLITS = {

    "train": {
        "csv": BASE / "train_metadata.csv",
        "folder": GENERATED / "FER2013Train",
    },

    "validation": {
        "csv": BASE / "validation_metadata.csv",
        "folder": GENERATED / "FER2013Valid",
    },

    "test": {
        "csv": BASE / "test_metadata.csv",
        "folder": GENERATED / "FER2013Test",
    },
}


# ============================================================
# FEATURE EXTRACTION
# ============================================================

@torch.inference_mode()
def extract_features(model, loader, expected_dim):

    model.eval()

    features = []
    labels = []
    indices = []

    total = len(loader.dataset)

    processed = 0

    for batch_idx, (images, batch_labels, batch_indices) in enumerate(loader):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        # CUDA autocast reduces VRAM usage.
        if DEVICE.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                batch_features = model(images)

        else:

            batch_features = model(images)

        batch_features = batch_features.float().cpu()

        features.append(batch_features)
        labels.append(batch_labels.cpu())
        indices.append(batch_indices.cpu())

        processed += images.size(0)

        if batch_idx % 50 == 0 or processed == total:

            print(
                f"      {processed:,}/{total:,} "
                f"({processed / total * 100:.1f}%)"
            )

    features = torch.cat(features, dim=0)
    labels = torch.cat(labels, dim=0)
    indices = torch.cat(indices, dim=0)

    if features.shape[1] != expected_dim:

        raise RuntimeError(
            f"Feature dimension mismatch: "
            f"expected {expected_dim}, "
            f"got {features.shape[1]}"
        )

    return features, labels, indices


# ============================================================
# SAVE
# ============================================================

def validate_existing_output(output_file, metadata_file, model_name, split, expected_dim, expected_rows):
    """Return True only when both saved artifacts are present and internally consistent."""
    if not output_file.is_file() or not metadata_file.is_file():
        return False
    try:
        payload = torch.load(output_file, map_location="cpu", weights_only=False)
        required = {"features", "labels", "indices", "model", "split"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            return False
        features = payload["features"]
        labels = payload["labels"]
        indices = payload["indices"]
        metadata = pd.read_csv(metadata_file)
        return (
            payload["model"] == model_name
            and payload["split"] == split
            and isinstance(features, torch.Tensor)
            and features.ndim == 2
            and features.shape == (expected_rows, expected_dim)
            and isinstance(labels, torch.Tensor)
            and labels.numel() == expected_rows
            and isinstance(indices, torch.Tensor)
            and indices.numel() == expected_rows
            and len(metadata) == expected_rows
            and torch.isfinite(features).all().item()
        )
    except Exception as exc:
        print(f"      Existing output failed validation ({exc}); regenerating.")
        return False


def save_features(
    model_name,
    split,
    features,
    labels,
    indices,
    dataframe
):
    output_file = OUTPUT / f"{model_name}_{split}.pt"
    metadata_file = OUTPUT / f"{model_name}_{split}_metadata.csv"

    order = indices.numpy().astype(np.int64)
    if len(order) != len(dataframe) or not np.array_equal(np.sort(order), np.arange(len(dataframe))):
        raise RuntimeError(f"Indices are not a complete permutation for {model_name}/{split}.")

    ordered_df = dataframe.iloc[order].copy()
    if not np.array_equal(ordered_df["label"].to_numpy(dtype=np.int64), labels.numpy().astype(np.int64)):
        raise RuntimeError(f"Label alignment failed for {model_name}/{split}.")

    payload = {
        "features": features.contiguous(),
        "labels": labels.contiguous(),
        "indices": indices.contiguous(),
        "model": model_name,
        "split": split,
        "seed": SEED,
        "feature_dim": int(features.shape[1]),
    }

    tmp_pt = output_file.with_suffix(output_file.suffix + ".tmp")
    tmp_csv = metadata_file.with_suffix(metadata_file.suffix + ".tmp")
    torch.save(payload, tmp_pt)
    ordered_df.to_csv(tmp_csv, index=False)
    tmp_pt.replace(output_file)
    tmp_csv.replace(metadata_file)

    print("      Saved:", output_file)
    print("      Shape:", tuple(features.shape))


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for model_name, config in MODELS.items():

        print()
        print("=" * 70)
        print(f"BACKBONE: {model_name.upper()}")
        print("=" * 70)

        # ----------------------------------------------------
        # Build model
        # ----------------------------------------------------

        model = config["model"]()

        model = model.to(DEVICE)

        model.eval()

        # Freeze parameters
        for parameter in model.parameters():
            parameter.requires_grad = False

        # ----------------------------------------------------
        # Process each split
        # ----------------------------------------------------

        for split, split_config in SPLITS.items():

            output_file = OUTPUT / f"{model_name}_{split}.pt"
            metadata_file = OUTPUT / f"{model_name}_{split}_metadata.csv"
            csv_path = split_config["csv"]
            image_folder = split_config["folder"]

            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing split metadata CSV: {csv_path}")
            if not image_folder.is_dir():
                raise FileNotFoundError(f"Missing image directory: {image_folder}")

            df = pd.read_csv(csv_path)
            missing_columns = {"image_name", "label"} - set(df.columns)
            if missing_columns:
                raise ValueError(f"{csv_path} is missing columns: {sorted(missing_columns)}")
            if df.empty:
                raise ValueError(f"Split metadata is empty: {csv_path}")
            if df["image_name"].isna().any() or df["label"].isna().any():
                raise ValueError(f"Null image_name/label values found in {csv_path}")
            if df["image_name"].duplicated().any():
                raise ValueError(f"Duplicate image_name values found in {csv_path}")
            try:
                df["label"] = df["label"].astype(np.int64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Labels must be integer class IDs in {csv_path}") from exc

            missing_images = [name for name in df["image_name"].tolist()
                              if not (image_folder / str(name)).is_file()]
            if missing_images:
                raise FileNotFoundError(
                    f"{len(missing_images)} images missing in {image_folder}; "
                    f"examples: {missing_images[:5]}"
                )

            if validate_existing_output(output_file, metadata_file, model_name, split,
                                        config["expected_dim"], len(df)):
                print(f"[SKIP] {model_name}/{split}: tensor and metadata passed validation.")
                continue

            print()
            print(
                f"Extracting {split}: "
                f"{split_config['csv'].name}"
            )

            dataset = FERPlusDataset(
                dataframe=df,
                image_folder=image_folder,
                transform=config["transform"],
            )

            loader = DataLoader(
                dataset,
                batch_size=config["batch_size"],
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=(DEVICE.type == "cuda"),
            )

            features, labels, indices = extract_features(
                model,
                loader,
                config["expected_dim"]
            )

            save_features(
                model_name=model_name,
                split=split,
                features=features,
                labels=labels,
                indices=indices,
                dataframe=df,
            )

            # Free memory after each split
            del features
            del labels
            del indices
            del dataset
            del loader

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        # Free model
        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        print()
        print(f"Completed backbone: {model_name}")


    print()
    print("=" * 70)
    print("ALL FEATURE EXTRACTION COMPLETED")
    print("=" * 70)

    print()
    print("Output directory:")
    print(OUTPUT)


if __name__ == "__main__":
    main()