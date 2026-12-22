# controlled_ablation_v1.py
# Controlled component ablation for FER+ adaptive multi-backbone fusion.
#
# Run from:
# C:\Users\ermik\OneDrive\Desktop\MIET\Facial_Emotion_Research\datasets\FERPlus
#
# First run only seed 42:
#   $env:FER_SEED="42"
#   python .\controlled_ablation_v1.py
#
# Variants:
# A1 Projection Only
# A2 Projection + Channel Attention
# A3 Projection + Adaptive Gate
# A4 Full V2 = Projection + Channel Attention + Adaptive Gate
#
# A0 Raw Fusion is NOT retrained here; use the already verified raw-fusion
# PCA/RBF-SVM baseline (8192 -> 686).
#
# All neural variants use the same:
#   branch dimension = 512
#   batch size = 128
#   max epochs = 40
#   AdamW lr = 3e-4
#   weight decay = 1e-4
#   class-weighted CE + label smoothing 0.05
#   ReduceLROnPlateau (factor 0.5, patience 3)
#   gradient clipping = 2.0
#   early stopping patience = 8
#   validation Macro-F1 for model selection
#
# PCA/SVM evaluation should be run after this script and must use:
#   PCA fit on TRAIN ONLY, 95% retained variance
#   same 8-config RBF-SVM grid
#   validation Macro-F1 selection
#   untouched TEST set for final evaluation.

import os
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

# ============================================================
# CONFIG
# ============================================================

# This script is stored in the repository's src/ directory, while FER+ data
# remain local under datasets/FERPlus/ and are not committed to GitHub.
SCRIPT_DIR = Path(__file__).resolve().parent
if SCRIPT_DIR.name.lower() == "src":
    REPO_ROOT = SCRIPT_DIR.parent
    DATA_ROOT = REPO_ROOT / "datasets" / "FERPlus"
elif SCRIPT_DIR.name.lower() == "ferplus":
    DATA_ROOT = SCRIPT_DIR
    REPO_ROOT = SCRIPT_DIR.parent.parent
elif (SCRIPT_DIR / "datasets" / "FERPlus").is_dir():
    REPO_ROOT = SCRIPT_DIR
    DATA_ROOT = REPO_ROOT / "datasets" / "FERPlus"
else:
    raise FileNotFoundError(
        "Could not locate datasets/FERPlus. Place this script in src/ "
        "or in the datasets/FERPlus directory."
    )

FEATURE_DIR = DATA_ROOT / "features"
SEED = int(os.environ.get("FER_SEED", "42"))
OUT_ROOT = FEATURE_DIR / f"controlled_ablation_seed{SEED}"

NUM_CLASSES = 8
CLASS_NAMES = [
    "anger", "contempt", "disgust", "fear",
    "happiness", "neutral", "sadness", "surprise"
]

RESNET_DIM = 2048
VGG_DIM = 4096
INCEPTION_DIM = 2048

BRANCH_DIM = 512
FUSED_DIM = 512

BATCH_SIZE = 128
EPOCHS = 40
LR = 3e-4
WEIGHT_DECAY = 1e-4
SCHEDULER_PATIENCE = 3
EARLY_STOPPING_PATIENCE = 8
GRAD_CLIP = 2.0

VARIANTS = ["A1_projection", "A2_attention", "A3_adaptive", "A4_full"]

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 78)
print("CONTROLLED COMPONENT ABLATION — FER+")
print("=" * 78)
print(f"Seed       : {SEED}")
print(f"Device     : {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU        : {torch.cuda.get_device_name(0)}")
print(f"Branch dim : {BRANCH_DIM}")
print(f"Batch size : {BATCH_SIZE}")
print(f"Epochs     : {EPOCHS}")
print()

# ============================================================
# DATA
# ============================================================

def load_pt(path):
    data = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(data, dict):
        X = data.get("features", data.get("X"))
        y = data.get("labels", data.get("y"))
        if X is None or y is None:
            raise KeyError(f"Could not find features/labels in {path}")
    elif isinstance(data, (tuple, list)):
        X, y = data[0], data[1]
    else:
        raise TypeError(f"Unsupported .pt format: {type(data)}")

    return X.float(), y.long()


def load_split(split):
    r, yr = load_pt(FEATURE_DIR / f"resnet50_{split}.pt")
    v, yv = load_pt(FEATURE_DIR / f"vgg16_{split}.pt")
    i, yi = load_pt(FEATURE_DIR / f"inception_v3_{split}.pt")

    expected_dims = (RESNET_DIM, VGG_DIM, INCEPTION_DIM)
    tensors = (r, v, i)
    names = ("ResNet50", "VGG16", "InceptionV3")
    for name, tensor, expected_dim, labels in zip(
        names, tensors, expected_dims, (yr, yv, yi)
    ):
        if tensor.ndim != 2 or tensor.shape[1] != expected_dim:
            raise ValueError(
                f"{split} {name} features must have shape [N, {expected_dim}], "
                f"got {tuple(tensor.shape)}"
            )
        if len(tensor) != len(labels):
            raise ValueError(f"{split} {name} feature/label count mismatch")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{split} {name} features contain NaN/Inf")

    if not (len(r) == len(v) == len(i)):
        raise ValueError(f"{split} backbone feature counts do not match")
    if not (torch.equal(yr, yv) and torch.equal(yr, yi)):
        raise ValueError(f"{split} backbone label arrays/order do not match")
    if yr.ndim != 1 or not torch.equal(torch.unique(yr), torch.arange(NUM_CLASSES)):
        raise ValueError(f"{split} labels must contain all class IDs 0..7")

    return r, v, i, yr


train_r, train_v, train_i, train_y = load_split("train")
val_r, val_v, val_i, val_y = load_split("validation")
test_r, test_v, test_i, test_y = load_split("test")

print("TRAIN:", train_r.shape, train_v.shape, train_i.shape, train_y.shape)
print("VAL  :", val_r.shape, val_v.shape, val_i.shape, val_y.shape)
print("TEST :", test_r.shape, test_v.shape, test_i.shape, test_y.shape)

EXPECTED_SPLIT_COUNTS = {"train": 26040, "validation": 3316, "test": 3285}
for split_name, labels in (("train", train_y), ("validation", val_y), ("test", test_y)):
    expected_count = EXPECTED_SPLIT_COUNTS[split_name]
    if len(labels) != expected_count:
        raise ValueError(
            f"Frozen FER+ {split_name} split must contain {expected_count} rows; "
            f"found {len(labels)}"
        )

class FusionDataset(Dataset):
    def __init__(self, r, v, i, y):
        self.r, self.v, self.i, self.y = r, v, i, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.r[idx], self.v[idx], self.i[idx], self.y[idx]


train_loader = DataLoader(
    FusionDataset(train_r, train_v, train_i, train_y),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# Sequential loader for feature extraction only.
# Keep shuffle=True for neural training, but preserve original row order
# when exporting features for PCA/SVM.
train_extract_loader = DataLoader(
    FusionDataset(train_r, train_v, train_i, train_y),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    pin_memory=torch.cuda.is_available()
)
val_loader = DataLoader(
    FusionDataset(val_r, val_v, val_i, val_y),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    pin_memory=torch.cuda.is_available()
)
test_loader = DataLoader(
    FusionDataset(test_r, test_v, test_i, test_y),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# ============================================================
# SHARED MODULES
# ============================================================

class ChannelAttention(nn.Module):
    """Same channel-attention mechanism used in V2."""
    def __init__(self, dim, reduction=16):
        super().__init__()
        hidden = max(dim // reduction, 16)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        a = self.fc(x)
        return x * a, a


class ProjectionBranch(nn.Module):
    """Same projection block used in V2, optionally with channel attention."""
    def __init__(self, input_dim, use_attention):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, BRANCH_DIM),
            nn.LayerNorm(BRANCH_DIM),
            nn.GELU(),
            nn.Dropout(0.10)
        )
        self.use_attention = use_attention
        self.attention = ChannelAttention(BRANCH_DIM) if use_attention else None

    def forward(self, x):
        x = self.project(x)
        if self.use_attention:
            x, a = self.attention(x)
        else:
            a = None
        return x, a


class AdaptiveGateFusion(nn.Module):
    """Same V2 1536 -> 512 -> 1536 sigmoid gate + 512 fusion."""
    def __init__(self):
        super().__init__()
        dim = BRANCH_DIM * 3

        self.gate = nn.Sequential(
            nn.Linear(dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, dim),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Linear(dim, FUSED_DIM),
            nn.LayerNorm(FUSED_DIM),
            nn.GELU(),
            nn.Dropout(0.20)
        )

    def forward(self, x):
        gates = self.gate(x)
        gated = x * gates
        fused = self.fusion(gated)
        return fused, gates


class AblationModel(nn.Module):
    """
    A1: projection only -> concat 1536 -> classifier
    A2: projection + channel attention -> concat 1536 -> classifier
    A3: projection -> concat 1536 -> adaptive gate -> 512 -> classifier
    A4: projection + attention -> concat 1536 -> adaptive gate -> 512 -> classifier
    """
    def __init__(self, variant):
        super().__init__()

        assert variant in VARIANTS
        self.variant = variant

        use_attention = variant in {"A2_attention", "A4_full"}
        use_adaptive = variant in {"A3_adaptive", "A4_full"}

        self.resnet = ProjectionBranch(RESNET_DIM, use_attention)
        self.vgg = ProjectionBranch(VGG_DIM, use_attention)
        self.inception = ProjectionBranch(INCEPTION_DIM, use_attention)

        self.use_adaptive = use_adaptive
        self.adaptive = AdaptiveGateFusion() if use_adaptive else None

        classifier_dim = FUSED_DIM if use_adaptive else BRANCH_DIM * 3

        self.classifier = nn.Sequential(
            nn.Linear(classifier_dim, 256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, r, v, i):
        r, ra = self.resnet(r)
        v, va = self.vgg(v)
        i, ia = self.inception(i)

        combined = torch.cat([r, v, i], dim=1)

        gates = None
        if self.use_adaptive:
            fused, gates = self.adaptive(combined)
        else:
            fused = combined

        logits = self.classifier(fused)

        return {
            "logits": logits,
            "fused": fused,
            "r_attention": ra,
            "v_attention": va,
            "i_attention": ia,
            "gates": gates
        }

# ============================================================
# METRICS / TRAINING
# ============================================================

counts = torch.bincount(train_y, minlength=NUM_CLASSES).float()
class_weights = counts.sum() / (NUM_CLASSES * counts)
class_weights = class_weights.to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.05
)


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_true = []
    all_pred = []

    for r, v, i, y in loader:
        r = r.to(DEVICE, non_blocking=True)
        v = v.to(DEVICE, non_blocking=True)
        i = i.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            out = model(r, v, i)
            loss = criterion(out["logits"], y)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

        total_loss += loss.item() * y.size(0)
        pred = out["logits"].argmax(dim=1)

        all_true.extend(y.detach().cpu().numpy())
        all_pred.extend(pred.detach().cpu().numpy())

    all_true = np.asarray(all_true)
    all_pred = np.asarray(all_pred)

    return {
        "loss": float(total_loss / len(loader.dataset)),
        "accuracy": float(np.mean(all_true == all_pred)),
        "macro_f1": float(f1_score(
            all_true, all_pred,
            labels=np.arange(NUM_CLASSES),
            average="macro",
            zero_division=0
        ))
    }


@torch.no_grad()
def extract_fused(model, loader):
    model.eval()
    fused = []
    labels = []

    for r, v, i, y in loader:
        r = r.to(DEVICE, non_blocking=True)
        v = v.to(DEVICE, non_blocking=True)
        i = i.to(DEVICE, non_blocking=True)

        out = model(r, v, i)
        fused.append(out["fused"].cpu())
        labels.append(y)

    return torch.cat(fused), torch.cat(labels)


def train_variant(variant):
    print()
    print("=" * 78)
    print(f"{variant.upper()}")
    print("=" * 78)

    # Reset seed before each variant so initialization/data-loader randomness
    # is controlled consistently across variants.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    model = AblationModel(variant).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=SCHEDULER_PATIENCE
    )

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0

    variant_dir = OUT_ROOT / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = variant_dir / "best_model.pt"

    history = []

    for epoch in range(1, EPOCHS + 1):
        train_m = run_epoch(model, train_loader, optimizer)
        val_m = run_epoch(model, val_loader, None)

        scheduler.step(val_m["macro_f1"])

        lr_now = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_accuracy": train_m["accuracy"],
            "train_macro_f1": train_m["macro_f1"],
            "val_loss": val_m["loss"],
            "val_accuracy": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "lr": lr_now
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Acc {train_m['accuracy']:.4f} | "
            f"Train F1 {train_m['macro_f1']:.4f} | "
            f"Val Acc {val_m['accuracy']:.4f} | "
            f"Val F1 {val_m['macro_f1']:.4f} | "
            f"LR {lr_now:.7f}"
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = epoch
            no_improve = 0

            torch.save({
                "variant": variant,
                "seed": SEED,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_val_macro_f1": best_val_f1
            }, best_model_path)

            print(f"  BEST MODEL SAVED — Val Macro-F1={best_val_f1:.6f}")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOPPING_PATIENCE:
            print("  Early stopping.")
            break

    with open(variant_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Neural test is reported only as supplementary information.
    test_m = run_epoch(model, test_loader, None)

    train_fused, train_labels = extract_fused(model, train_extract_loader)
    val_fused, val_labels = extract_fused(model, val_loader)
    test_fused, test_labels = extract_fused(model, test_loader)

    # Verify feature rows remain aligned with the original split labels.
    assert torch.equal(train_labels.cpu(), train_y.cpu()), (
        "TRAIN feature-label order mismatch!"
    )
    assert torch.equal(val_labels.cpu(), val_y.cpu()), (
        "VALIDATION feature-label order mismatch!"
    )
    assert torch.equal(test_labels.cpu(), test_y.cpu()), (
        "TEST feature-label order mismatch!"
    )
    print("Feature-label alignment: TRAIN / VAL / TEST PASSED")

    torch.save(
        {"features": train_fused, "labels": train_labels},
        variant_dir / "train_fused.pt"
    )
    torch.save(
        {"features": val_fused, "labels": val_labels},
        variant_dir / "validation_fused.pt"
    )
    torch.save(
        {"features": test_fused, "labels": test_labels},
        variant_dir / "test_fused.pt"
    )

    summary = {
        "variant": variant,
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_val_f1,
        "neural_test_accuracy": test_m["accuracy"],
        "neural_test_macro_f1": test_m["macro_f1"],
        "fused_dimension": int(train_fused.shape[1]),
        "train_shape": list(train_fused.shape),
        "validation_shape": list(val_fused.shape),
        "test_shape": list(test_fused.shape)
    }

    with open(variant_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print()
    print(f"{variant}: BEST VAL MACRO-F1 = {best_val_f1:.6f}")
    print(f"{variant}: neural TEST ACC    = {test_m['accuracy']:.6f}")
    print(f"{variant}: neural TEST MACRO-F1= {test_m['macro_f1']:.6f}")
    print(f"{variant}: fused dimension     = {train_fused.shape[1]}")
    print(f"Saved to: {variant_dir}")

    return summary


# ============================================================
# RUN
# ============================================================

# Create a fresh seed-specific output directory. Refuse to overwrite
# any previous run, including an incomplete run.
if OUT_ROOT.exists():
    raise FileExistsError(
        f"Output folder already exists: {OUT_ROOT}\\n"
        "Refusing to overwrite existing experiment results. "
        "Choose a new seed or archive the existing folder first."
    )
OUT_ROOT.mkdir(parents=True, exist_ok=False)

all_summaries = []

for variant in VARIANTS:
    all_summaries.append(train_variant(variant))

with open(OUT_ROOT / "ablation_summary.json", "w", encoding="utf-8") as f:
    json.dump(all_summaries, f, indent=2)

print()
print("=" * 78)
print("CONTROLLED ABLATION COMPLETE")
print("=" * 78)

for s in all_summaries:
    print(
        f"{s['variant']:18s} | "
        f"Val Macro-F1={s['best_validation_macro_f1']:.4f} | "
        f"Neural Test Acc={s['neural_test_accuracy']:.4f} | "
        f"Fused Dim={s['fused_dimension']}"
    )

print()
print("NEXT STEP:")
print("Run PCA + the identical 8-config RBF-SVM grid separately for A1-A4.")
print("Do not use the test set for SVM configuration selection.")
