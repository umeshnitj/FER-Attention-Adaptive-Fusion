import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# A2: ADAPTIVE FUSION-ONLY ABLATION
# No Channel Attention
# Adaptive Fusion retained
# ============================================================

# Repository layout: this script lives in <repo>/src; FER+ data remain external.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.environ.get("FER_DATA_DIR", os.path.join(REPO_ROOT, "datasets", "FERPlus"))
BASE_DIR = os.path.abspath(BASE_DIR)

FEATURE_DIR = os.path.join(BASE_DIR, "features")

OUTPUT_DIR = os.path.join(
    FEATURE_DIR,
    "adaptive_fusion_only_ablation_aligned"
)

RESULTS_DIR = os.path.join(
    REPO_ROOT, "results", "adaptive_fusion_only_ablation_aligned"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42

BATCH_SIZE = 128
EPOCHS = 40
LR = 3e-4
WEIGHT_DECAY = 1e-4

COMMON_DIM = 512
NUM_CLASSES = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# Paths
# ============================================================

TRAIN_FEATURES = {
    "resnet": os.path.join(
        FEATURE_DIR,
        "resnet50_train.pt"
    ),
    "vgg": os.path.join(
        FEATURE_DIR,
        "vgg16_train.pt"
    ),
    "inception": os.path.join(
        FEATURE_DIR,
        "inception_v3_train.pt"
    )
}

VAL_FEATURES = {
    "resnet": os.path.join(
        FEATURE_DIR,
        "resnet50_validation.pt"
    ),
    "vgg": os.path.join(
        FEATURE_DIR,
        "vgg16_validation.pt"
    ),
    "inception": os.path.join(
        FEATURE_DIR,
        "inception_v3_validation.pt"
    )
}

TEST_FEATURES = {
    "resnet": os.path.join(
        FEATURE_DIR,
        "resnet50_test.pt"
    ),
    "vgg": os.path.join(
        FEATURE_DIR,
        "vgg16_test.pt"
    ),
    "inception": os.path.join(
        FEATURE_DIR,
        "inception_v3_test.pt"
    )
}


# ============================================================
# Helper
# ============================================================

def load_tensor(path):

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if torch.is_tensor(data):
        return data.float()

    if isinstance(data, dict):

        for key in [
            "features",
            "fused_features",
            "data",
            "X"
        ]:

            if key in data:

                value = data[key]

                if torch.is_tensor(value):
                    return value.float()

                return torch.tensor(
                    value,
                    dtype=torch.float32
                )

    raise ValueError(
        f"Unsupported feature format: {path}"
    )


def load_split(feature_paths):

    resnet = load_tensor(
        feature_paths["resnet"]
    )

    vgg = load_tensor(
        feature_paths["vgg"]
    )

    inception = load_tensor(
        feature_paths["inception"]
    )

    return resnet, vgg, inception


# ============================================================
# Load labels
# ============================================================

META_DIR = BASE_DIR

train_meta = pd.read_csv(
    os.path.join(
        META_DIR,
        "train_metadata.csv"
    )
)

val_meta = pd.read_csv(
    os.path.join(
        META_DIR,
        "validation_metadata.csv"
    )
)

test_meta = pd.read_csv(
    os.path.join(
        META_DIR,
        "test_metadata.csv"
    )
)


def get_labels(df):

    if "label" in df.columns:
        return df["label"].to_numpy(
            dtype=np.int64
        )

    if "label_id" in df.columns:
        return df["label_id"].to_numpy(
            dtype=np.int64
        )

    raise ValueError(
        f"Label column not found: {df.columns.tolist()}"
    )


y_train = torch.tensor(
    get_labels(train_meta),
    dtype=torch.long
)

y_val = torch.tensor(
    get_labels(val_meta),
    dtype=torch.long
)

y_test = torch.tensor(
    get_labels(test_meta),
    dtype=torch.long
)


# ============================================================
# Model
# ============================================================

class AdaptiveFusionOnly(nn.Module):

    def __init__(
        self,
        common_dim=512,
        num_classes=8
    ):

        super().__init__()

        # ----------------------------------------------------
        # Backbone projections
        # ----------------------------------------------------

        self.resnet_projection = nn.Sequential(
            nn.Linear(2048, common_dim),
            nn.LayerNorm(common_dim),
            nn.GELU(),
            nn.Dropout(0.10)
        )

        self.vgg_projection = nn.Sequential(
            nn.Linear(4096, common_dim),
            nn.LayerNorm(common_dim),
            nn.GELU(),
            nn.Dropout(0.10)
        )

        self.inception_projection = nn.Sequential(
            nn.Linear(2048, common_dim),
            nn.LayerNorm(common_dim),
            nn.GELU(),
            nn.Dropout(0.10)
        )

        # ----------------------------------------------------
        # Adaptive fusion gate
        #
        # IMPORTANT:
        # No channel attention is used here.
        # ----------------------------------------------------

        self.adaptive_gate = nn.Sequential(
            nn.Linear(
                common_dim * 3,
                common_dim
            ),
            nn.GELU(),
            nn.Linear(
                common_dim,
                common_dim * 3
            ),
            nn.Sigmoid()
        )

        # ----------------------------------------------------
        # Fusion projection
        # ----------------------------------------------------

        self.fusion_projection = nn.Sequential(
            nn.Linear(
                common_dim * 3,
                common_dim
            ),
            nn.LayerNorm(common_dim),
            nn.GELU(),
            nn.Dropout(0.10)
        )

        # ----------------------------------------------------
        # Classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(common_dim, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, num_classes)
        )

    def forward(
        self,
        resnet,
        vgg,
        inception,
        return_features=False
    ):

        r = self.resnet_projection(resnet)
        v = self.vgg_projection(vgg)
        i = self.inception_projection(inception)

        concat = torch.cat(
            [r, v, i],
            dim=1
        )

        # Adaptive channel gate
        gate = self.adaptive_gate(concat)

        gated = concat * gate

        fused = self.fusion_projection(gated)

        logits = self.classifier(fused)

        if return_features:
            return logits, fused, gate

        return logits


# ============================================================
# Load features
# ============================================================

print("=" * 70)
print("A2 ADAPTIVE FUSION-ONLY ABLATION")
print("=" * 70)

print(f"\nDevice: {DEVICE}")

if torch.cuda.is_available():
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )


print("\nLoading TRAIN features...")

train_r, train_v, train_i = load_split(
    TRAIN_FEATURES
)

print("Loading VALIDATION features...")

val_r, val_v, val_i = load_split(
    VAL_FEATURES
)

print("Loading TEST features...")

test_r, test_v, test_i = load_split(
    TEST_FEATURES
)


print("\nFeature shapes:")

print(
    f"ResNet train     : {train_r.shape}"
)

print(
    f"VGG train        : {train_v.shape}"
)

print(
    f"Inception train  : {train_i.shape}"
)

print(
    f"ResNet validation : {val_r.shape}"
)

print(
    f"VGG validation    : {val_v.shape}"
)

print(
    f"Inception validation: {val_i.shape}"
)

print(
    f"ResNet test      : {test_r.shape}"
)

print(
    f"VGG test         : {test_v.shape}"
)

print(
    f"Inception test   : {test_i.shape}"
)


# ============================================================
# Dataset
# ============================================================

train_dataset = TensorDataset(
    train_r,
    train_v,
    train_i,
    y_train
)

val_dataset = TensorDataset(
    val_r,
    val_v,
    val_i,
    y_val
)

test_dataset = TensorDataset(
    test_r,
    test_v,
    test_i,
    y_test
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# Deterministic loader used ONLY for exporting train features.
# Keep shuffle=True for stochastic mini-batch training.
train_extract_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# Fail early if feature rows and metadata labels do not align by count.
assert len(train_r) == len(y_train), (
    f"Train feature/label count mismatch: {len(train_r)} vs {len(y_train)}"
)
assert len(val_r) == len(y_val), (
    f"Validation feature/label count mismatch: {len(val_r)} vs {len(y_val)}"
)
assert len(test_r) == len(y_test), (
    f"Test feature/label count mismatch: {len(test_r)} vs {len(y_test)}"
)

# Frozen FER+ split and feature integrity checks.
EXPECTED_COUNTS = {"train": 26040, "validation": 3316, "test": 3285}
EXPECTED_DIMS = {"resnet": 2048, "vgg": 4096, "inception": 2048}
for split, tensors, labels in [
    ("train", (train_r, train_v, train_i), y_train),
    ("validation", (val_r, val_v, val_i), y_val),
    ("test", (test_r, test_v, test_i), y_test),
]:
    if len(labels) != EXPECTED_COUNTS[split]:
        raise ValueError(f"{split}: expected {EXPECTED_COUNTS[split]} rows, got {len(labels)}")
    for name, tensor in zip(("resnet", "vgg", "inception"), tensors):
        if tensor.ndim != 2 or tensor.shape[1] != EXPECTED_DIMS[name]:
            raise ValueError(f"{split}/{name}: expected [N,{EXPECTED_DIMS[name]}], got {tuple(tensor.shape)}")
        if tensor.shape[0] != EXPECTED_COUNTS[split]:
            raise ValueError(f"{split}/{name}: unexpected row count {tensor.shape[0]}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{split}/{name}: NaN/Inf detected")
    if labels.min().item() < 0 or labels.max().item() >= NUM_CLASSES:
        raise ValueError(f"{split}: labels must be in [0,{NUM_CLASSES-1}]")
if set(y_train.tolist()) != set(range(NUM_CLASSES)):
    raise ValueError("Training split does not contain all 8 classes")

# Row-order equivalence cannot be proven from feature-only tensors; the upstream
# feature extractor must preserve the frozen metadata order for all backbones.



# ============================================================
# Class weights
# ============================================================

class_counts = np.bincount(
    y_train.numpy(),
    minlength=NUM_CLASSES
)

class_weights = (
    len(y_train)
    /
    (
        NUM_CLASSES *
        np.maximum(class_counts, 1)
    )
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print("\nTraining class counts:")

for idx, count in enumerate(class_counts):

    print(
        f"{CLASS_NAMES[idx]:12s}: {count}"
    )


print("\nClass weights:")

for idx, weight in enumerate(
    class_weights.detach().cpu().numpy()
):

    print(
        f"{CLASS_NAMES[idx]:12s}: {weight:.6f}"
    )


# ============================================================
# Model
# ============================================================

model = AdaptiveFusionOnly(
    common_dim=COMMON_DIM,
    num_classes=NUM_CLASSES
).to(DEVICE)


criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.05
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
    patience=4
)


# ============================================================
# Metrics
# ============================================================

def macro_f1_from_predictions(
    y_true,
    y_pred,
    num_classes=NUM_CLASSES
):
    """
    Compute macro-F1 without scikit-learn/scipy.
    This avoids the Windows scipy DLL issue.
    """

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    f1_scores = []

    for cls in range(num_classes):

        true_positive = np.sum(
            (y_true == cls) &
            (y_pred == cls)
        )

        false_positive = np.sum(
            (y_true != cls) &
            (y_pred == cls)
        )

        false_negative = np.sum(
            (y_true == cls) &
            (y_pred != cls)
        )

        precision_den = (
            true_positive +
            false_positive
        )

        recall_den = (
            true_positive +
            false_negative
        )

        if precision_den == 0:
            precision = 0.0
        else:
            precision = (
                true_positive /
                precision_den
            )

        if recall_den == 0:
            recall = 0.0
        else:
            recall = (
                true_positive /
                recall_den
            )

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = (
                2.0 *
                precision *
                recall /
                (precision + recall)
            )

        f1_scores.append(f1)

    return float(
        np.mean(f1_scores)
    )


def evaluate(loader):

    model.eval()

    all_true = []
    all_pred = []

    total_loss = 0.0
    total_count = 0

    with torch.no_grad():

        for (
            resnet,
            vgg,
            inception,
            labels
        ) in loader:

            resnet = resnet.to(
                DEVICE,
                non_blocking=True
            )

            vgg = vgg.to(
                DEVICE,
                non_blocking=True
            )

            inception = inception.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(
                resnet,
                vgg,
                inception
            )

            loss = criterion(
                logits,
                labels
            )

            preds = torch.argmax(
                logits,
                dim=1
            )

            total_loss += (
                loss.item() *
                labels.size(0)
            )

            total_count += labels.size(0)

            all_true.extend(
                labels.cpu().numpy()
            )

            all_pred.extend(
                preds.cpu().numpy()
            )

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)

    accuracy = np.mean(
        y_true == y_pred
    )

    macro_f1 = macro_f1_from_predictions(
        y_true,
        y_pred
    )

    return (
        total_loss / total_count,
        accuracy,
        macro_f1
    )


# ============================================================
# Training
# ============================================================

best_val_f1 = -1.0
best_epoch = -1

history = []

patience = 8
epochs_without_improvement = 0

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)


for epoch in range(1, EPOCHS + 1):

    model.train()

    running_loss = 0.0
    total = 0

    train_true = []
    train_pred = []

    for (
        resnet,
        vgg,
        inception,
        labels
    ) in train_loader:

        resnet = resnet.to(
            DEVICE,
            non_blocking=True
        )

        vgg = vgg.to(
            DEVICE,
            non_blocking=True
        )

        inception = inception.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            resnet,
            vgg,
            inception
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += (
            loss.item() *
            labels.size(0)
        )

        total += labels.size(0)

        preds = torch.argmax(
            logits,
            dim=1
        )

        train_true.extend(
            labels.detach().cpu().numpy()
        )

        train_pred.extend(
            preds.detach().cpu().numpy()
        )

    train_loss = running_loss / total

    train_f1 = macro_f1_from_predictions(
        np.array(train_true),
        np.array(train_pred)
    )

    val_loss, val_acc, val_f1 = evaluate(
        val_loader
    )

    scheduler.step(val_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    # --------------------------------------------------------
    # Mean adaptive gates
    # --------------------------------------------------------

    model.eval()

    gate_sum = torch.zeros(
        3,
        device=DEVICE
    )

    gate_count = 0

    with torch.no_grad():

        for (
            resnet,
            vgg,
            inception,
            labels
        ) in val_loader:

            resnet = resnet.to(DEVICE)
            vgg = vgg.to(DEVICE)
            inception = inception.to(DEVICE)

            _, _, gate = model(
                resnet,
                vgg,
                inception,
                return_features=True
            )

            gate = gate.view(
                gate.size(0),
                3,
                COMMON_DIM
            )

            branch_gate = gate.mean(
                dim=2
            )

            gate_sum += branch_gate.sum(
                dim=0
            )

            gate_count += branch_gate.size(0)

    mean_gate = (
        gate_sum /
        gate_count
    ).detach().cpu().numpy()

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "lr": current_lr,
        "resnet_gate": float(mean_gate[0]),
        "vgg_gate": float(mean_gate[1]),
        "inception_gate": float(mean_gate[2])
    }

    history.append(record)

    print(
        f"\nEpoch {epoch}/{EPOCHS}"
    )

    print(
        f"Train Loss={train_loss:.4f} "
        f"Train Macro-F1={train_f1:.4f}"
    )

    print(
        f"Val Loss={val_loss:.4f} "
        f"Val Acc={val_acc:.4f} "
        f"Val Macro-F1={val_f1:.4f}"
    )

    print(
        f"Adaptive Gates: "
        f"ResNet={mean_gate[0]:.4f} "
        f"VGG={mean_gate[1]:.4f} "
        f"Inception={mean_gate[2]:.4f}"
    )

    print(
        f"Learning Rate={current_lr:.8f}"
    )


    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        best_epoch = epoch

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            os.path.join(
                RESULTS_DIR,
                "best_model.pth"
            )
        )

        with open(
            os.path.join(
                RESULTS_DIR,
                "best_model_info.json"
            ),
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                {
                    "best_epoch": best_epoch,
                    "validation_accuracy": val_acc,
                    "validation_macro_f1": val_f1
                },
                f,
                indent=4
            )

        print(
            ">>> Best model saved."
        )

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement: "
            f"{epochs_without_improvement}/{patience}"
        )

        if epochs_without_improvement >= patience:

            print(
                "\nEarly stopping triggered."
            )

            break


# ============================================================
# Save training history
# ============================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "training_history.csv"
    ),
    index=False
)


# ============================================================
# Load best model
# ============================================================

print("\n" + "=" * 70)
print("BEST MODEL EVALUATION")
print("=" * 70)

best_model_path = os.path.join(
    RESULTS_DIR,
    "best_model.pth"
)

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=DEVICE,
        weights_only=True
    )
)


# ============================================================
# Validation
# ============================================================

val_loss, val_acc, val_f1 = evaluate(
    val_loader
)

print(
    f"\nBest Epoch: {best_epoch}"
)

print(
    f"Best Validation Accuracy: "
    f"{val_acc:.6f}"
)

print(
    f"Best Validation Macro-F1: "
    f"{val_f1:.6f}"
)


# ============================================================
# Test
# ============================================================

test_loss, test_acc, test_f1 = evaluate(
    test_loader
)

print(
    f"\nFinal Test Accuracy: "
    f"{test_acc:.6f}"
)

print(
    f"Final Test Macro-F1: "
    f"{test_f1:.6f}"
)


# ============================================================
# Extract fused features
# ============================================================

def extract_fused_features(loader):

    model.eval()

    all_features = []
    all_gates = []

    with torch.no_grad():

        for (
            resnet,
            vgg,
            inception,
            labels
        ) in loader:

            resnet = resnet.to(DEVICE)
            vgg = vgg.to(DEVICE)
            inception = inception.to(DEVICE)

            _, fused, gate = model(
                resnet,
                vgg,
                inception,
                return_features=True
            )

            all_features.append(
                fused.cpu()
            )

            all_gates.append(
                gate.cpu()
            )

    return (
        torch.cat(
            all_features,
            dim=0
        ),
        torch.cat(
            all_gates,
            dim=0
        )
    )


print("\n" + "=" * 70)
print("EXTRACTING A2 FUSED FEATURES")
print("=" * 70)

train_fused, train_gates = extract_fused_features(
    train_extract_loader
)

val_fused, val_gates = extract_fused_features(
    val_loader
)

test_fused, test_gates = extract_fused_features(
    test_loader
)

assert train_fused.shape[0] == len(y_train), (
    "Exported train feature count does not match train labels."
)
assert val_fused.shape[0] == len(y_val), (
    "Exported validation feature count does not match validation labels."
)
assert test_fused.shape[0] == len(y_test), (
    "Exported test feature count does not match test labels."
)


print(
    f"Train fused: {train_fused.shape}"
)

print(
    f"Validation fused: {val_fused.shape}"
)

print(
    f"Test fused: {test_fused.shape}"
)


# ============================================================
# Save features
# ============================================================

torch.save(
    train_fused,
    os.path.join(
        OUTPUT_DIR,
        "train_fused.pt"
    )
)

torch.save(
    val_fused,
    os.path.join(
        OUTPUT_DIR,
        "validation_fused.pt"
    )
)

torch.save(
    test_fused,
    os.path.join(
        OUTPUT_DIR,
        "test_fused.pt"
    )
)

torch.save(
    train_gates,
    os.path.join(
        OUTPUT_DIR,
        "train_gates.pt"
    )
)

torch.save(
    val_gates,
    os.path.join(
        OUTPUT_DIR,
        "validation_gates.pt"
    )
)

torch.save(
    test_gates,
    os.path.join(
        OUTPUT_DIR,
        "test_gates.pt"
    )
)

# ============================================================
# Final summary
# ============================================================

summary = {
    "method": "Adaptive Fusion-only Ablation",
    "channel_attention": False,
    "adaptive_fusion": True,
    "common_dimension": COMMON_DIM,
    "best_epoch": best_epoch,
    "validation_accuracy": float(val_acc),
    "validation_macro_f1": float(val_f1),
    "test_accuracy": float(test_acc),
    "test_macro_f1": float(test_f1),
    "train_fused_shape": list(
        train_fused.shape
    ),
    "validation_fused_shape": list(
        val_fused.shape
    ),
    "test_fused_shape": list(
        test_fused.shape
    )
}

with open(
    os.path.join(
        RESULTS_DIR,
        "final_summary.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


print("\n" + "=" * 70)
print("A2 ADAPTIVE FUSION-ONLY COMPLETE")
print("=" * 70)

print(
    "\nFeatures saved to:"
)

print(OUTPUT_DIR)

print(
    "\nResults saved to:"
)

print(RESULTS_DIR)