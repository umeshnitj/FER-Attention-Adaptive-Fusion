import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# CONFIG
# ============================================================

# Resolve repository root whether this script is stored in the repository
# root or in its src/ directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
if os.path.basename(SCRIPT_DIR).lower() == "src" and os.path.isdir(
    os.path.join(PARENT_DIR, "features")
):
    PROJECT_ROOT = PARENT_DIR
elif os.path.isdir(os.path.join(SCRIPT_DIR, "features")):
    PROJECT_ROOT = SCRIPT_DIR
elif os.path.isdir(os.path.join(PARENT_DIR, "features")):
    PROJECT_ROOT = PARENT_DIR
else:
    PROJECT_ROOT = os.environ.get("FER_PROJECT_ROOT", SCRIPT_DIR)

FEATURE_DIR = os.path.join(PROJECT_ROOT, "features")
OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "results", "attention_only_ablation"
)
FUSED_DIR = os.path.join(
    FEATURE_DIR, "attention_only_ablation_aligned"
)

EXPECTED_COUNTS = {"train": 26040, "validation": 3316, "test": 3285}
EXPECTED_DIMS = {"resnet": 2048, "vgg": 4096, "inception": 2048}

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FUSED_DIR, exist_ok=True)


FILES = {
    "train": {
        "resnet": os.path.join(
            FEATURE_DIR, "resnet50_train.pt"
        ),
        "vgg": os.path.join(
            FEATURE_DIR, "vgg16_train.pt"
        ),
        "inception": os.path.join(
            FEATURE_DIR, "inception_v3_train.pt"
        ),
    },
    "validation": {
        "resnet": os.path.join(
            FEATURE_DIR, "resnet50_validation.pt"
        ),
        "vgg": os.path.join(
            FEATURE_DIR, "vgg16_validation.pt"
        ),
        "inception": os.path.join(
            FEATURE_DIR, "inception_v3_validation.pt"
        ),
    },
    "test": {
        "resnet": os.path.join(
            FEATURE_DIR, "resnet50_test.pt"
        ),
        "vgg": os.path.join(
            FEATURE_DIR, "vgg16_test.pt"
        ),
        "inception": os.path.join(
            FEATURE_DIR, "inception_v3_test.pt"
        ),
    }
}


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

NUM_CLASSES = 8

BATCH_SIZE = 128
EPOCHS = 40

LR = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 8

BRANCH_DIM = 512

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(path):

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Feature file not found: {path}")

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )
    if not isinstance(data, dict) or "features" not in data or "labels" not in data:
        raise KeyError(
            f"{path} must contain 'features' and 'labels' entries."
        )

    X = torch.as_tensor(data["features"]).float()
    y = torch.as_tensor(data["labels"]).long()

    if X.ndim != 2:
        raise ValueError(f"{path}: expected 2-D features, got {tuple(X.shape)}")
    if y.ndim != 1 or len(X) != len(y):
        raise ValueError(f"{path}: feature/label shape mismatch.")
    if not torch.isfinite(X).all():
        raise ValueError(f"{path}: features contain NaN or Inf.")
    if len(y) and (int(y.min()) < 0 or int(y.max()) >= NUM_CLASSES):
        raise ValueError(f"{path}: labels must be integer IDs 0..{NUM_CLASSES - 1}.")

    # Optional provenance fields are compared across backbones when present.
    metadata = {
        key: data[key] for key in ("indices", "image_names", "filenames")
        if key in data
    }
    return X, y, metadata


def load_split(split):

    r, yr, mr = load_features(FILES[split]["resnet"])
    v, yv, mv = load_features(FILES[split]["vgg"])
    i, yi, mi = load_features(FILES[split]["inception"])

    expected_n = EXPECTED_COUNTS[split]
    if not (len(r) == len(v) == len(i) == len(yr) == expected_n):
        raise ValueError(
            f"{split}: expected {expected_n} aligned samples; got "
            f"ResNet={len(r)}, VGG={len(v)}, Inception={len(i)}, labels={len(yr)}."
        )
    if not torch.equal(yr, yv) or not torch.equal(yr, yi):
        raise ValueError(f"{split}: backbone label arrays are not identical.")

    for name, tensor in (("resnet", r), ("vgg", v), ("inception", i)):
        expected_dim = EXPECTED_DIMS[name]
        if tensor.shape[1] != expected_dim:
            raise ValueError(
                f"{split}/{name}: expected {expected_dim}-D features, "
                f"got {tensor.shape[1]}."
            )

    # Compare available sample-order metadata. If metadata is absent from all
    # backbones, ordering cannot be independently established by this script.
    for key in ("indices", "image_names", "filenames"):
        present = [key in m for m in (mr, mv, mi)]
        if any(present) and not all(present):
            raise ValueError(
                f"{split}: '{key}' is present for only some backbones."
            )
        if all(present):
            values = [m[key] for m in (mr, mv, mi)]
            norm = [list(x) if not isinstance(x, torch.Tensor) else x.tolist()
                    for x in values]
            if not (norm[0] == norm[1] == norm[2]):
                raise ValueError(
                    f"{split}: backbone sample ordering differs for '{key}'."
                )

    return r, v, i, yr


print("=" * 75)
print("ABLATION A1 — CHANNEL ATTENTION ONLY")
print("=" * 75)

print(f"Device : {DEVICE}")

if torch.cuda.is_available():
    print(
        f"GPU : {torch.cuda.get_device_name(0)}"
    )


train_r, train_v, train_i, train_y = load_split(
    "train"
)

val_r, val_v, val_i, val_y = load_split(
    "validation"
)

test_r, test_v, test_i, test_y = load_split(
    "test"
)

print(
    f"Train : {train_r.shape}"
)

print(
    f"Val   : {val_r.shape}"
)

print(
    f"Test  : {test_r.shape}"
)

print(
    "NOTE: sample-order alignment is verified only when the feature "
    "checkpoints contain matching indices/image_names/filenames metadata. "
    "Matching labels alone do not prove row-wise alignment."
)


# ============================================================
# DATASET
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


train_loader = DataLoader(
    FusionDataset(
        train_r,
        train_v,
        train_i,
        train_y
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    FusionDataset(
        val_r,
        val_v,
        val_i,
        val_y
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    FusionDataset(
        test_r,
        test_v,
        test_i,
        test_y
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# IMPORTANT:
# Use a separate non-shuffled loader for exporting TRAIN features.
# The training loader remains shuffled for stochastic optimization.
train_extract_loader = DataLoader(
    FusionDataset(
        train_r,
        train_v,
        train_i,
        train_y
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# CHANNEL ATTENTION
# ============================================================

class ChannelAttention(nn.Module):

    def __init__(
        self,
        dim,
        reduction=16
    ):

        super().__init__()

        hidden = max(
            dim // reduction,
            16
        )

        self.fc = nn.Sequential(

            nn.Linear(
                dim,
                hidden
            ),

            nn.ReLU(inplace=True),

            nn.Linear(
                hidden,
                dim
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        weights = self.fc(x)

        return x * weights


# ============================================================
# BRANCH
# ============================================================

class Branch(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.project = nn.Sequential(

            nn.Linear(
                input_dim,
                BRANCH_DIM
            ),

            nn.LayerNorm(
                BRANCH_DIM
            ),

            nn.GELU(),

            nn.Dropout(0.10)
        )

        self.attention = ChannelAttention(
            BRANCH_DIM
        )

    def forward(self, x):

        x = self.project(x)

        x = self.attention(x)

        return x


# ============================================================
# ATTENTION-ONLY MODEL
# ============================================================

class AttentionOnlyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.resnet = Branch(2048)

        self.vgg = Branch(4096)

        self.inception = Branch(2048)

        self.classifier = nn.Sequential(

            nn.Linear(
                1536,
                256
            ),

            nn.GELU(),

            nn.Dropout(0.30),

            nn.Linear(
                256,
                NUM_CLASSES
            )
        )

    def forward(self, r, v, i):

        r = self.resnet(r)

        v = self.vgg(v)

        i = self.inception(i)

        fused = torch.cat(
            [r, v, i],
            dim=1
        )

        logits = self.classifier(
            fused
        )

        return fused, logits


model = AttentionOnlyModel().to(
    DEVICE
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

counts = torch.bincount(
    train_y,
    minlength=NUM_CLASSES
).float()

if torch.any(counts == 0):
    missing = torch.where(counts == 0)[0].tolist()
    raise ValueError(
        f"Training split is missing class IDs: {missing}; "
        "cannot compute inverse-frequency class weights safely."
    )

class_weights = counts.sum() / (NUM_CLASSES * counts)

class_weights = class_weights.to(
    DEVICE
)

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
    patience=3
)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = np.mean(
        y_true == y_pred
    )

    f1_values = []

    for c in range(NUM_CLASSES):

        tp = np.sum(
            (y_true == c)
            &
            (y_pred == c)
        )

        fp = np.sum(
            (y_true != c)
            &
            (y_pred == c)
        )

        fn = np.sum(
            (y_true == c)
            &
            (y_pred != c)
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        f1 = (
            2 * precision * recall
            /
            (precision + recall)
            if precision + recall > 0
            else 0
        )

        f1_values.append(f1)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(
            np.mean(f1_values)
        ),
        "class_f1": f1_values
    }


# ============================================================
# TRAIN
# ============================================================

def train_epoch():

    model.train()

    total_loss = 0

    y_true = []
    y_pred = []

    for r, v, i, y in train_loader:

        r = r.to(DEVICE)
        v = v.to(DEVICE)
        i = i.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        _, logits = model(
            r,
            v,
            i
        )

        loss = criterion(
            logits,
            y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            2.0
        )

        optimizer.step()

        total_loss += (
            loss.item()
            * y.size(0)
        )

        pred = torch.argmax(
            logits,
            dim=1
        )

        y_true.extend(
            y.detach().cpu().numpy()
        )

        y_pred.extend(
            pred.detach().cpu().numpy()
        )

    m = calculate_metrics(
        y_true,
        y_pred
    )

    return (
        total_loss / len(train_y),
        m
    )


# ============================================================
# EVALUATE
# ============================================================

@torch.no_grad()
def evaluate(loader):

    model.eval()

    total_loss = 0

    y_true = []
    y_pred = []

    for r, v, i, y in loader:

        r = r.to(DEVICE)
        v = v.to(DEVICE)
        i = i.to(DEVICE)
        y = y.to(DEVICE)

        fused, logits = model(
            r,
            v,
            i
        )

        loss = criterion(
            logits,
            y
        )

        total_loss += (
            loss.item()
            * y.size(0)
        )

        pred = torch.argmax(
            logits,
            dim=1
        )

        y_true.extend(
            y.cpu().numpy()
        )

        y_pred.extend(
            pred.cpu().numpy()
        )

    m = calculate_metrics(
        y_true,
        y_pred
    )

    return (
        total_loss / len(loader.dataset),
        m
    )


# ============================================================
# TRAINING
# ============================================================

best_f1 = -1

best_epoch = 0

patience_count = 0

history = []

best_file = os.path.join(
    OUTPUT_DIR,
    "best_attention_only.pth"
)

history_file = os.path.join(
    OUTPUT_DIR,
    "history.json"
)


print("\n" + "=" * 75)
print("TRAINING ATTENTION-ONLY")
print("=" * 75)


for epoch in range(
    1,
    EPOCHS + 1
):

    start = time.time()

    train_loss, train_m = (
        train_epoch()
    )

    val_loss, val_m = evaluate(
        val_loader
    )

    scheduler.step(
        val_m["macro_f1"]
    )

    elapsed = time.time() - start

    print(
        "\n" + "-" * 75
    )

    print(
        f"Epoch {epoch}/{EPOCHS}"
    )

    print(
        f"Train Loss     : "
        f"{train_loss:.6f}"
    )

    print(
        f"Train Accuracy : "
        f"{train_m['accuracy']:.6f}"
    )

    print(
        f"Train Macro-F1 : "
        f"{train_m['macro_f1']:.6f}"
    )

    print(
        f"Val Loss       : "
        f"{val_loss:.6f}"
    )

    print(
        f"Val Accuracy   : "
        f"{val_m['accuracy']:.6f}"
    )

    print(
        f"Val Macro-F1   : "
        f"{val_m['macro_f1']:.6f}"
    )

    print(
        f"LR             : "
        f"{optimizer.param_groups[0]['lr']:.8f}"
    )

    print(
        f"Time           : "
        f"{elapsed:.2f} sec"
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy":
            train_m["accuracy"],
        "train_macro_f1":
            train_m["macro_f1"],
        "val_loss": val_loss,
        "val_accuracy":
            val_m["accuracy"],
        "val_macro_f1":
            val_m["macro_f1"]
    })

    if val_m["macro_f1"] > best_f1:

        best_f1 = val_m["macro_f1"]

        best_epoch = epoch

        patience_count = 0

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "best_val_macro_f1":
                    best_f1
            },
            best_file
        )

        print(
            "\n*** BEST ATTENTION-ONLY MODEL SAVED ***"
        )

    else:

        patience_count += 1

        print(
            f"\nNo improvement: "
            f"{patience_count}/{PATIENCE}"
        )

    with open(
        history_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=4
        )

    if patience_count >= PATIENCE:

        print(
            "\nEarly stopping."
        )

        break


# ============================================================
# BEST MODEL
# ============================================================

checkpoint = torch.load(
    best_file,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model"]
)


# ============================================================
# FINAL TEST
# ============================================================

_, val_m = evaluate(
    val_loader
)

_, test_m = evaluate(
    test_loader
)


print("\n" + "=" * 75)
print("ATTENTION-ONLY FINAL RESULTS")
print("=" * 75)

print(
    f"Best Epoch       : {best_epoch}"
)

print(
    f"Validation Acc   : "
    f"{val_m['accuracy']:.6f}"
)

print(
    f"Validation Macro-F1 : "
    f"{val_m['macro_f1']:.6f}"
)

print(
    f"Test Accuracy    : "
    f"{test_m['accuracy']:.6f}"
)

print(
    f"Test Macro-F1    : "
    f"{test_m['macro_f1']:.6f}"
)


# ============================================================
# EXTRACT FEATURES
# ============================================================

@torch.no_grad()
def extract_features(loader, split):

    model.eval()

    features = []
    labels = []

    for r, v, i, y in loader:

        r = r.to(DEVICE)
        v = v.to(DEVICE)
        i = i.to(DEVICE)

        fused, _ = model(
            r,
            v,
            i
        )

        features.append(
            fused.float().cpu()
        )

        labels.append(y)

    features = torch.cat(
        features
    )

    labels = torch.cat(
        labels
    )

    # Export order is deterministic and aligned with the original split.
    assert len(features) == len(labels)

    path = os.path.join(
        FUSED_DIR,
        f"{split}_fused.pt"
    )

    torch.save(
        {
            "features": features,
            "labels": labels
        },
        path
    )

    print(
        f"{split:<12}: "
        f"{tuple(features.shape)}"
    )


print(
    "\nExtracting attention-only features..."
)

extract_features(
    train_extract_loader,
    "train"
)

extract_features(
    val_loader,
    "validation"
)

extract_features(
    test_loader,
    "test"
)


# ============================================================
# SAVE RESULT
# ============================================================

result = {

    "method":
        "Channel Attention Only",

    "best_epoch":
        best_epoch,

    "validation_accuracy":
        float(val_m["accuracy"]),

    "validation_macro_f1":
        float(val_m["macro_f1"]),

    "test_accuracy":
        float(test_m["accuracy"]),

    "test_macro_f1":
        float(test_m["macro_f1"]),

    "feature_dimension":
        1536
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "results.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        result,
        f,
        indent=4
    )


print("\n" + "=" * 75)
print("ATTENTION-ONLY COMPLETE")
print("=" * 75)

print(
    f"Best Validation Macro-F1 : "
    f"{best_f1:.6f}"
)

print(
    f"Test Accuracy             : "
    f"{test_m['accuracy']:.6f}"
)

print(
    f"Test Macro-F1             : "
    f"{test_m['macro_f1']:.6f}"
)

print(
    "\nFeatures:"
)

print(
    FUSED_DIR
)

print("=" * 75)