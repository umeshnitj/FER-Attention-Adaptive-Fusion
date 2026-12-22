
# ============================================================
# controlled_ablation_v2_matched.py
#
# Matched-dimensional controlled ablation for FER+
#
# A1: Projection + Common Compression
# A2: Projection + Channel Attention + Common Compression
# A3: Projection + Adaptive Gating + Fusion
# A4: Projection + Channel Attention + Adaptive Gating + Fusion
#
# ALL VARIANTS OUTPUT EXACTLY 512-D FEATURES.
#
# Run:
#   $env:FER_SEED="42"
#   python .\controlled_ablation_v2_matched.py
#
# Then repeat:
#   $env:FER_SEED="123"
#   python .\controlled_ablation_v2_matched.py
#
#   $env:FER_SEED="2024"
#   python .\controlled_ablation_v2_matched.py
#
# IMPORTANT:
# - Does not overwrite existing experiments.
# - PCA/SVM evaluation is a separate experiment.
# - Test set is never used for model selection.
# ============================================================

import os
import json
import random
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

from fer_paths import get_feature_dir

FEATURE_DIR = get_feature_dir(__file__)

SEED = int(os.environ.get("FER_SEED", "42"))

OUT_ROOT = (
    FEATURE_DIR /
    f"controlled_ablation_matched_seed{SEED}"
)

NUM_CLASSES = 8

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
LABEL_SMOOTHING = 0.05

NUM_WORKERS = 0

VARIANTS = [
    "A1_projection",
    "A2_attention",
    "A3_adaptive",
    "A4_full"
]


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 78)
print("MATCHED-DIMENSION CONTROLLED ABLATION — FER+")
print("=" * 78)

print("Seed       :", SEED)
print("Device     :", DEVICE)

if torch.cuda.is_available():
    print("GPU        :", torch.cuda.get_device_name(0))

print("Branch dim :", BRANCH_DIM)
print("Fused dim  :", FUSED_DIM)
print("Batch size :", BATCH_SIZE)
print("Epochs     :", EPOCHS)
print()


# ============================================================
# 3. LOAD FEATURE FILES
# ============================================================

def load_pt(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required feature file not found: {path}"
        )

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(data, dict):

        X = data.get(
            "features",
            data.get("X")
        )

        y = data.get(
            "labels",
            data.get("y")
        )

        if X is None or y is None:
            raise KeyError(
                f"Missing features/labels in {path}"
            )

    elif isinstance(data, (tuple, list)):

        X, y = data[0], data[1]

    else:

        raise TypeError(
            f"Unsupported file format: {type(data)}"
        )

    X = torch.as_tensor(X).float()
    y = torch.as_tensor(y).long()

    if X.ndim != 2:
        raise ValueError(
            f"Expected 2-D features in {path}, got {X.shape}"
        )

    if y.ndim != 1:
        raise ValueError(
            f"Expected 1-D labels in {path}, got {y.shape}"
        )

    if len(X) != len(y):
        raise ValueError(
            f"Feature-label count mismatch in {path}"
        )

    if not torch.isfinite(X).all():
        raise ValueError(
            f"Non-finite feature values found in {path}"
        )

    if y.min() < 0 or y.max() >= NUM_CLASSES:
        raise ValueError(
            f"Unexpected class IDs in {path}"
        )

    return X, y


def load_split(split):

    r, yr = load_pt(
        FEATURE_DIR / f"resnet50_{split}.pt"
    )

    v, yv = load_pt(
        FEATURE_DIR / f"vgg16_{split}.pt"
    )

    i, yi = load_pt(
        FEATURE_DIR / f"inception_v3_{split}.pt"
    )

    if not (len(r) == len(v) == len(i)):
        raise ValueError(
            f"Backbone sample count mismatch: {split}"
        )

    if not (
        torch.equal(yr, yv)
        and torch.equal(yr, yi)
    ):
        raise ValueError(
            f"Backbone label mismatch: {split}"
        )

    if r.shape[1] != RESNET_DIM:
        raise ValueError(f"Unexpected ResNet dimension: {r.shape}")

    if v.shape[1] != VGG_DIM:
        raise ValueError(f"Unexpected VGG dimension: {v.shape}")

    if i.shape[1] != INCEPTION_DIM:
        raise ValueError(
            f"Unexpected Inception dimension: {i.shape}"
        )

    return r, v, i, yr


train_r, train_v, train_i, train_y = load_split("train")

val_r, val_v, val_i, val_y = load_split("validation")

test_r, test_v, test_i, test_y = load_split("test")


print("DATASET SHAPES")

print("TRAIN:", train_r.shape, train_v.shape,
      train_i.shape, train_y.shape)

print("VAL  :", val_r.shape, val_v.shape,
      val_i.shape, val_y.shape)

print("TEST :", test_r.shape, test_v.shape,
      test_i.shape, test_y.shape)

print()


# ============================================================
# 4. DATASET AND DATALOADERS
# ============================================================

class FusionDataset(Dataset):

    def __init__(self, r, v, i, y):

        self.r = r
        self.v = v
        self.i = i
        self.y = y

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return (
            self.r[idx],
            self.v[idx],
            self.i[idx],
            self.y[idx]
        )


train_dataset = FusionDataset(
    train_r, train_v, train_i, train_y
)

val_dataset = FusionDataset(
    val_r, val_v, val_i, val_y
)

test_dataset = FusionDataset(
    test_r, test_v, test_i, test_y
)


def make_loader(dataset, shuffle):

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )


train_loader = make_loader(
    train_dataset, shuffle=True
)

train_extract_loader = make_loader(
    train_dataset, shuffle=False
)

val_loader = make_loader(
    val_dataset, shuffle=False
)

test_loader = make_loader(
    test_dataset, shuffle=False
)


# ============================================================
# 5. SHARED ARCHITECTURE MODULES
# ============================================================

class ChannelAttention(nn.Module):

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

        attention = self.fc(x)

        return x * attention, attention


class ProjectionBranch(nn.Module):

    def __init__(self, input_dim, use_attention):

        super().__init__()

        self.project = nn.Sequential(

            nn.Linear(input_dim, BRANCH_DIM),

            nn.LayerNorm(BRANCH_DIM),

            nn.GELU(),

            nn.Dropout(0.10)
        )

        self.use_attention = use_attention

        self.attention = (
            ChannelAttention(BRANCH_DIM)
            if use_attention
            else None
        )

    def forward(self, x):

        x = self.project(x)

        attention = None

        if self.use_attention:

            x, attention = self.attention(x)

        return x, attention


class AdaptiveGateFusion(nn.Module):

    def __init__(self):

        super().__init__()

        input_dim = BRANCH_DIM * 3

        self.gate = nn.Sequential(

            nn.Linear(input_dim, 512),

            nn.LayerNorm(512),

            nn.GELU(),

            nn.Dropout(0.20),

            nn.Linear(512, input_dim),

            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(

            nn.Linear(input_dim, FUSED_DIM),

            nn.LayerNorm(FUSED_DIM),

            nn.GELU(),

            nn.Dropout(0.20)
        )

    def forward(self, x):

        gates = self.gate(x)

        gated_features = x * gates

        fused = self.fusion(gated_features)

        return fused, gates


# ============================================================
# 6. MATCHED-DIMENSION ABLATION MODEL
# ============================================================

class AblationModel(nn.Module):

    """
    A1:
        Projection -> Concatenation -> Common Compression

    A2:
        Projection -> Channel Attention
        -> Concatenation -> Common Compression

    A3:
        Projection -> Concatenation
        -> Adaptive Gating -> Fusion

    A4:
        Projection -> Channel Attention
        -> Concatenation -> Adaptive Gating -> Fusion

    All variants produce 512-D fused features.
    """

    def __init__(self, variant):

        super().__init__()

        if variant not in VARIANTS:
            raise ValueError(
                f"Unknown variant: {variant}"
            )

        self.variant = variant

        use_attention = variant in {
            "A2_attention",
            "A4_full"
        }

        use_adaptive = variant in {
            "A3_adaptive",
            "A4_full"
        }

        self.resnet = ProjectionBranch(
            RESNET_DIM,
            use_attention
        )

        self.vgg = ProjectionBranch(
            VGG_DIM,
            use_attention
        )

        self.inception = ProjectionBranch(
            INCEPTION_DIM,
            use_attention
        )

        self.use_adaptive = use_adaptive

        if use_adaptive:

            self.adaptive = AdaptiveGateFusion()

            self.compression = None

        else:

            self.adaptive = None

            # Matched 1536 -> 512 compression for A1 and A2.
            self.compression = nn.Sequential(

                nn.Linear(
                    BRANCH_DIM * 3,
                    FUSED_DIM
                ),

                nn.LayerNorm(FUSED_DIM),

                nn.GELU(),

                nn.Dropout(0.20)
            )

        # Same classifier input dimension for every variant.
        self.classifier = nn.Sequential(

            nn.Linear(FUSED_DIM, 256),

            nn.GELU(),

            nn.Dropout(0.30),

            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, r, v, i):

        r, ra = self.resnet(r)

        v, va = self.vgg(v)

        i, ia = self.inception(i)

        combined = torch.cat(
            [r, v, i],
            dim=1
        )

        gates = None

        if self.use_adaptive:

            fused, gates = self.adaptive(combined)

        else:

            fused = self.compression(combined)

        if fused.shape[1] != FUSED_DIM:

            raise RuntimeError(
                f"{self.variant}: Expected {FUSED_DIM}-D, "
                f"received {fused.shape[1]}-D"
            )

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
# 7. ARCHITECTURE SMOKE TEST
# ============================================================

def architecture_smoke_test():

    print("=" * 78)
    print("ARCHITECTURE SMOKE TEST")
    print("=" * 78)

    dummy_r = torch.randn(
        2, RESNET_DIM, device=DEVICE
    )

    dummy_v = torch.randn(
        2, VGG_DIM, device=DEVICE
    )

    dummy_i = torch.randn(
        2, INCEPTION_DIM, device=DEVICE
    )

    parameter_summary = {}

    for variant in VARIANTS:

        model = AblationModel(variant).to(DEVICE)

        model.eval()

        with torch.no_grad():

            output = model(
                dummy_r,
                dummy_v,
                dummy_i
            )

        fused_shape = tuple(
            output["fused"].shape
        )

        logits_shape = tuple(
            output["logits"].shape
        )

        total_params = sum(
            p.numel()
            for p in model.parameters()
        )

        trainable_params = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        assert fused_shape == (2, FUSED_DIM)

        assert logits_shape == (2, NUM_CLASSES)

        parameter_summary[variant] = {

            "total_parameters": int(total_params),

            "trainable_parameters": int(trainable_params),

            "fused_dimension": FUSED_DIM
        }

        print(
            f"{variant:18s} | "
            f"Fused={fused_shape} | "
            f"Logits={logits_shape} | "
            f"Parameters={total_params:,}"
        )

        del model

    print()
    print("ALL FOUR VARIANTS PASSED.")
    print("Every variant produces exactly 512-D features.")
    print()

    return parameter_summary


PARAMETER_SUMMARY = architecture_smoke_test()


# ============================================================
# 8. LOSS FUNCTION
# ============================================================

counts = torch.bincount(
    train_y,
    minlength=NUM_CLASSES
).float()

if torch.any(counts == 0):

    raise ValueError(
        "At least one class is missing from training data."
    )

class_weights = (
    counts.sum() /
    (NUM_CLASSES * counts)
).to(DEVICE)

criterion = nn.CrossEntropyLoss(

    weight=class_weights,

    label_smoothing=LABEL_SMOOTHING
)


# ============================================================
# 9. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    return {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=np.arange(NUM_CLASSES),
                average="macro",
                zero_division=0
            )
        )
    }


# ============================================================
# 10. TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0

    all_true = []

    all_pred = []

    for r, v, i, y in loader:

        r = r.to(
            DEVICE,
            non_blocking=True
        )

        v = v.to(
            DEVICE,
            non_blocking=True
        )

        i = i.to(
            DEVICE,
            non_blocking=True
        )

        y = y.to(
            DEVICE,
            non_blocking=True
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):

            output = model(r, v, i)

            loss = criterion(
                output["logits"],
                y
            )

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    GRAD_CLIP
                )

                optimizer.step()

        total_loss += (
            loss.item() * y.size(0)
        )

        predictions = (
            output["logits"].argmax(dim=1)
        )

        all_true.extend(
            y.detach().cpu().numpy()
        )

        all_pred.extend(
            predictions.detach().cpu().numpy()
        )

    metrics = calculate_metrics(
        all_true,
        all_pred
    )

    metrics["loss"] = float(
        total_loss / len(loader.dataset)
    )

    return metrics


# ============================================================
# 11. FEATURE EXTRACTION
# ============================================================

@torch.no_grad()
def extract_fused(model, loader):

    model.eval()

    fused_features = []

    labels = []

    for r, v, i, y in loader:

        r = r.to(
            DEVICE,
            non_blocking=True
        )

        v = v.to(
            DEVICE,
            non_blocking=True
        )

        i = i.to(
            DEVICE,
            non_blocking=True
        )

        output = model(r, v, i)

        fused = output["fused"]

        if fused.shape[1] != FUSED_DIM:

            raise RuntimeError(
                "Unexpected fused feature dimension."
            )

        fused_features.append(
            fused.cpu()
        )

        labels.append(
            y.cpu()
        )

    return (
        torch.cat(fused_features, dim=0),
        torch.cat(labels, dim=0)
    )


# ============================================================
# 12. TRAIN ONE VARIANT
# ============================================================

def train_variant(variant):

    print()
    print("=" * 78)
    print("TRAINING:", variant)
    print("=" * 78)

    # Identical seed initialization for matched variants.
    set_seed(SEED)

    model = AblationModel(variant).to(DEVICE)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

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

    best_state = None

    no_improve = 0

    history = []

    variant_dir = OUT_ROOT / variant

    variant_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    checkpoint_path = (
        variant_dir / "best_model.pt"
    )

    for epoch in range(1, EPOCHS + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer=None
        )

        scheduler.step(
            val_metrics["macro_f1"]
        )

        current_lr = optimizer.param_groups[0]["lr"]

        row = {

            "epoch": epoch,

            "train_loss": train_metrics["loss"],

            "train_accuracy": train_metrics["accuracy"],

            "train_macro_f1": train_metrics["macro_f1"],

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_macro_f1": val_metrics["macro_f1"],

            "learning_rate": current_lr
        }

        history.append(row)

        print(

            f"Epoch {epoch:02d}/{EPOCHS} | "

            f"Train Loss={train_metrics['loss']:.4f} | "

            f"Train Acc={train_metrics['accuracy']:.4f} | "

            f"Val Acc={val_metrics['accuracy']:.4f} | "

            f"Val Macro-F1={val_metrics['macro_f1']:.4f} | "

            f"LR={current_lr:.7f}"
        )

        # Checkpoint selection ONLY using validation Macro-F1.
        if val_metrics["macro_f1"] > best_val_f1:

            best_val_f1 = val_metrics["macro_f1"]

            best_epoch = epoch

            no_improve = 0

            best_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(

                {

                    "variant": variant,

                    "seed": SEED,

                    "epoch": epoch,

                    "best_validation_macro_f1": best_val_f1,

                    "model_state_dict": best_state,

                    "fused_dimension": FUSED_DIM,

                    "total_parameters": int(total_params),

                    "trainable_parameters": int(trainable_params)

                },

                checkpoint_path
            )

            print(
                f"  BEST CHECKPOINT SAVED "
                f"(Val Macro-F1={best_val_f1:.6f})"
            )

        else:

            no_improve += 1

        if no_improve >= EARLY_STOPPING_PATIENCE:

            print("  Early stopping.")

            break

    # Save training history.
    with open(
        variant_dir / "training_history.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=2
        )

    if best_state is None:

        raise RuntimeError(
            f"No valid checkpoint generated for {variant}"
        )

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # Extract train / validation / test features.
    # Test data is used only for feature extraction here.
    # No test metric is used for checkpoint selection.
    # --------------------------------------------------------

    train_fused, train_labels = extract_fused(
        model,
        train_extract_loader
    )

    val_fused, val_labels = extract_fused(
        model,
        val_loader
    )

    test_fused, test_labels = extract_fused(
        model,
        test_loader
    )

    # --------------------------------------------------------
    # Verify feature-label ordering.
    # --------------------------------------------------------

    if not torch.equal(
        train_labels,
        train_y.cpu()
    ):

        raise RuntimeError(
            "TRAIN feature-label alignment failed."
        )

    if not torch.equal(
        val_labels,
        val_y.cpu()
    ):

        raise RuntimeError(
            "VALIDATION feature-label alignment failed."
        )

    if not torch.equal(
        test_labels,
        test_y.cpu()
    ):

        raise RuntimeError(
            "TEST feature-label alignment failed."
        )

    # Verify dimensions.
    assert train_fused.shape[1] == FUSED_DIM

    assert val_fused.shape[1] == FUSED_DIM

    assert test_fused.shape[1] == FUSED_DIM

    print("Feature-label alignment: PASSED")

    print("Train features:", tuple(train_fused.shape))

    print("Val features  :", tuple(val_fused.shape))

    print("Test features :", tuple(test_fused.shape))

    # --------------------------------------------------------
    # Save extracted features.
    # --------------------------------------------------------

    torch.save(

        {
            "features": train_fused,
            "labels": train_labels
        },

        variant_dir / "train_fused.pt"
    )

    torch.save(

        {
            "features": val_fused,
            "labels": val_labels
        },

        variant_dir / "validation_fused.pt"
    )

    torch.save(

        {
            "features": test_fused,
            "labels": test_labels
        },

        variant_dir / "test_fused.pt"
    )

    # --------------------------------------------------------
    # Save variant summary.
    # --------------------------------------------------------

    summary = {

        "variant": variant,

        "seed": SEED,

        "best_epoch": best_epoch,

        "best_validation_macro_f1": best_val_f1,

        "fused_dimension": FUSED_DIM,

        "total_parameters": int(total_params),

        "trainable_parameters": int(trainable_params),

        "train_shape": list(train_fused.shape),

        "validation_shape": list(val_fused.shape),

        "test_shape": list(test_fused.shape),

        "feature_label_alignment": "PASSED",

        "test_metrics_used_for_selection": False
    }

    with open(
        variant_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print()
    print("VARIANT COMPLETE:", variant)

    print("Best epoch:", best_epoch)

    print("Best validation Macro-F1:", best_val_f1)

    print("Trainable parameters:", f"{trainable_params:,}")

    print("Fused dimension:", FUSED_DIM)

    print("Output:", variant_dir)

    return summary


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    # Refuse to overwrite existing experiment outputs.
    if OUT_ROOT.exists():

        raise FileExistsError(

            f"\nOutput folder already exists:\n{OUT_ROOT}\n\n"

            "No files were overwritten.\n"

            "Use a new experiment folder or archive the old run."
        )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=False
    )

    # Save run configuration.
    config = {

        "experiment": "matched_dimension_controlled_ablation",

        "seed": SEED,

        "variants": VARIANTS,

        "branch_dimension": BRANCH_DIM,

        "fused_dimension": FUSED_DIM,

        "batch_size": BATCH_SIZE,

        "epochs": EPOCHS,

        "learning_rate": LR,

        "weight_decay": WEIGHT_DECAY,

        "scheduler_patience": SCHEDULER_PATIENCE,

        "early_stopping_patience": EARLY_STOPPING_PATIENCE,

        "label_smoothing": LABEL_SMOOTHING,

        "gradient_clipping": GRAD_CLIP,

        "checkpoint_selection": "Validation Macro-F1",

        "test_set_used_for_selection": False,

        "device": str(DEVICE),

        "parameter_summary": PARAMETER_SUMMARY
    }

    with open(
        OUT_ROOT / "experiment_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=2
        )

    all_summaries = []

    for variant in VARIANTS:

        summary = train_variant(variant)

        all_summaries.append(summary)

    # Save overall summary.
    with open(
        OUT_ROOT / "ablation_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_summaries,
            f,
            indent=2
        )

    # Final verification.
    dimensions = [
        item["fused_dimension"]
        for item in all_summaries
    ]

    if dimensions != [FUSED_DIM] * len(VARIANTS):

        raise RuntimeError(
            "Final matched-dimension verification failed."
        )

    print()
    print("=" * 78)
    print("MATCHED-DIMENSION ABLATION COMPLETED")
    print("=" * 78)

    print(
        f"{'Variant':20s} "
        f"{'Val Macro-F1':>15s} "
        f"{'Parameters':>18s} "
        f"{'Dimension':>12s}"
    )

    for item in all_summaries:

        print(

            f"{item['variant']:20s} "

            f"{item['best_validation_macro_f1']:15.5f} "

            f"{item['trainable_parameters']:18,d} "

            f"{item['fused_dimension']:12d}"
        )

    print()
    print("ALL VARIANTS HAVE MATCHED 512-D OUTPUT.")
    print("Test set was not used for checkpoint selection.")
    print()
    print("Output directory:")
    print(OUT_ROOT)

    print()
    print("NEXT:")
    print("Run the separate common-dimensional PCA + RBF-SVM evaluation.")


if __name__ == "__main__":

    main()
