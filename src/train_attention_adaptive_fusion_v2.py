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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# The script may live in the repository root or in src/. Allow an explicit
# project root, otherwise detect the root from the expected feature directory.
PROJECT_ROOT = os.environ.get("FER_PROJECT_ROOT", "").strip()
if PROJECT_ROOT:
    BASE_DIR = os.path.abspath(os.path.expanduser(PROJECT_ROOT))
else:
    candidates = [SCRIPT_DIR, os.path.dirname(SCRIPT_DIR)]
    BASE_DIR = next(
        (candidate for candidate in candidates
         if os.path.isdir(os.path.join(candidate, "features"))),
        SCRIPT_DIR
    )

FEATURE_DIR = os.path.join(BASE_DIR, "features")

SEED = int(os.environ.get("FER_SEED", "42"))

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "results",
    f"attention_adaptive_fusion_v2_seed{SEED}"
)

FUSED_DIR = os.path.join(
    FEATURE_DIR,
    f"attention_adaptive_fusion_v2_seed{SEED}"
)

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

RESNET_DIM = 2048
VGG_DIM = 4096
INCEPTION_DIM = 2048

BRANCH_DIM = 512
FUSED_DIM = 512

BATCH_SIZE = 128
EPOCHS = 40

LR = 3e-4
WEIGHT_DECAY = 1e-4

PATIENCE = 8
RESUME = os.environ.get("FER_RESUME", "0").strip().lower() in {"1", "true", "yes"}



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

print(f"Random seed : {SEED}")


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 75)
print("V2 — CHANNEL ATTENTION + ADAPTIVE CHANNEL FUSION")
print("=" * 75)

print(f"Device : {DEVICE}")

if torch.cuda.is_available():
    print(
        f"GPU    : "
        f"{torch.cuda.get_device_name(0)}"
    )

print(f"Branch dimension : {BRANCH_DIM}")
print(f"Fused dimension  : {FUSED_DIM}")
print(f"Batch size       : {BATCH_SIZE}")
print(f"Epochs           : {EPOCHS}")
print(f"Resume enabled   : {RESUME}")


# ============================================================
# FEATURE LOADER
# ============================================================

def load_features(path):

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(data, dict):

        if "features" in data:
            X = data["features"]
        elif "X" in data:
            X = data["X"]
        else:
            raise KeyError(
                f"No features found in {path}"
            )

        if "labels" in data:
            y = data["labels"]
        elif "y" in data:
            y = data["y"]
        else:
            raise KeyError(
                f"No labels found in {path}"
            )

    elif isinstance(data, (list, tuple)):

        X = data[0]
        y = data[1]

    else:

        raise TypeError(
            f"Unsupported format: {type(data)}"
        )

    return X.float(), y.long()


def load_split(split):

    print(
        f"\nLoading {split.upper()}..."
    )

    r, yr = load_features(
        FILES[split]["resnet"]
    )

    v, yv = load_features(
        FILES[split]["vgg"]
    )

    i, yi = load_features(
        FILES[split]["inception"]
    )

    assert len(r) == len(v) == len(i)

    assert torch.equal(yr, yv)
    assert torch.equal(yr, yi)

    print(
        f"ResNet50    : {tuple(r.shape)}"
    )

    print(
        f"VGG16       : {tuple(v.shape)}"
    )

    print(
        f"InceptionV3 : {tuple(i.shape)}"
    )

    print(
        f"Labels      : {tuple(yr.shape)}"
    )

    return r, v, i, yr


train_r, train_v, train_i, train_y = load_split(
    "train"
)

val_r, val_v, val_i, val_y = load_split(
    "validation"
)

test_r, test_v, test_i, test_y = load_split(
    "test"
)


# ============================================================
# DATASET
# ============================================================

class FusionDataset(Dataset):

    def __init__(
        self,
        r,
        v,
        i,
        y
    ):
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


train_ds = FusionDataset(
    train_r,
    train_v,
    train_i,
    train_y
)

val_ds = FusionDataset(
    val_r,
    val_v,
    val_i,
    val_y
)

test_ds = FusionDataset(
    test_r,
    test_v,
    test_i,
    test_y
)


train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# Preserve the original sample order when exporting train features.
train_extract_loader = DataLoader(
    train_ds,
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

        return x * weights, weights


# ============================================================
# BACKBONE BRANCH
# ============================================================

class Branch(nn.Module):

    def __init__(
        self,
        input_dim
    ):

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

        x, attention = self.attention(x)

        return x, attention


# ============================================================
# ADAPTIVE CHANNEL FUSION
# ============================================================

class AdaptiveChannelFusion(nn.Module):

    def __init__(self):

        super().__init__()

        input_dim = BRANCH_DIM * 3

        self.gate = nn.Sequential(

            nn.Linear(
                input_dim,
                512
            ),

            nn.LayerNorm(512),

            nn.GELU(),

            nn.Dropout(0.20),

            nn.Linear(
                512,
                input_dim
            ),

            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(

            nn.Linear(
                input_dim,
                FUSED_DIM
            ),

            nn.LayerNorm(
                FUSED_DIM
            ),

            nn.GELU(),

            nn.Dropout(0.20)
        )

    def forward(self, r, v, i):

        combined = torch.cat(
            [r, v, i],
            dim=1
        )

        gates = self.gate(
            combined
        )

        gated = (
            combined * gates
        )

        fused = self.fusion(
            gated
        )

        return fused, gates


# ============================================================
# COMPLETE MODEL
# ============================================================

class Model(nn.Module):

    def __init__(self):

        super().__init__()

        self.resnet = Branch(
            RESNET_DIM
        )

        self.vgg = Branch(
            VGG_DIM
        )

        self.inception = Branch(
            INCEPTION_DIM
        )

        self.adaptive_fusion = (
            AdaptiveChannelFusion()
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                FUSED_DIM,
                256
            ),

            nn.GELU(),

            nn.Dropout(0.30),

            nn.Linear(
                256,
                NUM_CLASSES
            )
        )

    def forward(
        self,
        r,
        v,
        i
    ):

        r, r_attention = self.resnet(r)

        v, v_attention = self.vgg(v)

        i, i_attention = self.inception(i)

        fused, gates = (
            self.adaptive_fusion(
                r,
                v,
                i
            )
        )

        logits = self.classifier(
            fused
        )

        return {
            "logits": logits,
            "fused": fused,
            "r_attention": r_attention,
            "v_attention": v_attention,
            "i_attention": i_attention,
            "gates": gates
        }


model = Model().to(DEVICE)


# ============================================================
# CLASS WEIGHTS
# ============================================================

counts = torch.bincount(
    train_y,
    minlength=NUM_CLASSES
).float()

class_weights = (
    counts.sum()
    /
    (NUM_CLASSES * counts)
)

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

def metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = np.mean(
        y_true == y_pred
    )

    f1s = []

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

        f1s.append(f1)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(np.mean(f1s)),
        "class_f1": f1s
    }


# ============================================================
# TRAIN
# ============================================================

def train_epoch():

    model.train()

    total_loss = 0

    true = []
    pred = []

    for r, v, i, y in train_loader:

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

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(
            r,
            v,
            i
        )

        loss = criterion(
            output["logits"],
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
            *
            y.size(0)
        )

        p = torch.argmax(
            output["logits"],
            dim=1
        )

        true.extend(
            y.detach().cpu().numpy()
        )

        pred.extend(
            p.detach().cpu().numpy()
        )

    m = metrics(
        true,
        pred
    )

    return (
        total_loss / len(train_ds),
        m
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(loader):

    model.eval()

    total_loss = 0

    true = []
    pred = []

    all_gates = []

    for r, v, i, y in loader:

        r = r.to(DEVICE)
        v = v.to(DEVICE)
        i = i.to(DEVICE)
        y = y.to(DEVICE)

        output = model(
            r,
            v,
            i
        )

        loss = criterion(
            output["logits"],
            y
        )

        total_loss += (
            loss.item()
            *
            y.size(0)
        )

        p = torch.argmax(
            output["logits"],
            dim=1
        )

        true.extend(
            y.cpu().numpy()
        )

        pred.extend(
            p.cpu().numpy()
        )

        all_gates.append(
            output["gates"]
            .cpu()
        )

    m = metrics(
        true,
        pred
    )

    gates = torch.cat(
        all_gates,
        dim=0
    )

    return (
        total_loss / len(loader.dataset),
        m,
        gates
    )


# ============================================================
# CHECKPOINTS
# ============================================================

BEST_FILE = os.path.join(
    OUTPUT_DIR,
    "best_v2.pth"
)

LATEST_FILE = os.path.join(
    OUTPUT_DIR,
    "latest_v2.pth"
)

HISTORY_FILE = os.path.join(
    OUTPUT_DIR,
    "history_v2.json"
)


# ============================================================
# TRAINING LOOP
# ============================================================

best_f1 = -1
history = []
start_epoch = 1
patience_count = 0

if RESUME:
    if not os.path.isfile(LATEST_FILE):
        raise FileNotFoundError(
            f"FER_RESUME is enabled, but checkpoint was not found: {LATEST_FILE}"
        )

    resume_checkpoint = torch.load(
        LATEST_FILE, map_location=DEVICE, weights_only=False
    )
    required_keys = {"epoch", "model", "optimizer", "scheduler", "best_f1", "history"}
    missing_keys = required_keys.difference(resume_checkpoint)
    if missing_keys:
        raise KeyError(f"Resume checkpoint is missing keys: {sorted(missing_keys)}")

    model.load_state_dict(resume_checkpoint["model"])
    optimizer.load_state_dict(resume_checkpoint["optimizer"])
    scheduler.load_state_dict(resume_checkpoint["scheduler"])
    best_f1 = float(resume_checkpoint["best_f1"])
    history = resume_checkpoint["history"]
    start_epoch = int(resume_checkpoint["epoch"]) + 1

    if "patience_count" in resume_checkpoint:
        patience_count = int(resume_checkpoint["patience_count"])
    else:
        # Backward compatibility for older checkpoints created before patience was saved.
        best_epoch_index = max(
            range(len(history)),
            key=lambda idx: history[idx]["val_macro_f1"]
        ) if history else -1
        patience_count = len(history) - best_epoch_index - 1

    rng_state = resume_checkpoint.get("rng_state")
    if rng_state is not None:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng_state["cuda"])
    else:
        print("WARNING: Legacy checkpoint has no RNG snapshot; exact epoch-level replay is not guaranteed.")

    print(
        f"Resumed from epoch {resume_checkpoint['epoch']}; "
        f"next epoch={start_epoch}; best_val_macro_f1={best_f1:.6f}; "
        f"patience={patience_count}/{PATIENCE}"
    )

    if patience_count >= PATIENCE:
        print("Checkpoint already reached the early-stopping patience limit; no further training epochs will run.")
        start_epoch = EPOCHS + 1


print("\n" + "=" * 75)
print("V2 TRAINING")
print("=" * 75)


for epoch in range(
    start_epoch,
    EPOCHS + 1
):

    start = time.time()

    train_loss, train_m = (
        train_epoch()
    )

    val_loss, val_m, val_gates = (
        evaluate(
            val_loader
        )
    )

    scheduler.step(
        val_m["macro_f1"]
    )

    elapsed = (
        time.time() - start
    )

    mean_gates = (
        val_gates.mean(
            dim=0
        ).numpy()
    )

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
        f"Epoch time     : "
        f"{elapsed:.2f} sec"
    )

    # --------------------------------------------------------
    # Adaptive gate diagnostics
    # --------------------------------------------------------

    gate_mean = mean_gates.reshape(
        3,
        BRANCH_DIM
    ).mean(
        axis=1
    )

    print(
        "\nMean adaptive gate:"
    )

    print(
        f"  ResNet50    : "
        f"{gate_mean[0]:.4f}"
    )

    print(
        f"  VGG16       : "
        f"{gate_mean[1]:.4f}"
    )

    print(
        f"  InceptionV3 : "
        f"{gate_mean[2]:.4f}"
    )

    record = {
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
            val_m["macro_f1"],
        "gate_resnet":
            float(gate_mean[0]),
        "gate_vgg":
            float(gate_mean[1]),
        "gate_inception":
            float(gate_mean[2])
    }

    history.append(record)

    # --------------------------------------------------------
    # Best checkpoint and early-stopping state
    # --------------------------------------------------------

    if val_m["macro_f1"] > best_f1:

        best_f1 = val_m["macro_f1"]
        patience_count = 0

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "best_f1": best_f1,
                "validation": val_m
            },
            BEST_FILE
        )

        print("\n*** BEST V2 MODEL SAVED ***")
        print(f"Best Val Macro-F1: {best_f1:.6f}")

    else:
        patience_count += 1
        print(f"\nNo improvement: {patience_count}/{PATIENCE}")

    # Save after updating best_f1/patience so the checkpoint is self-consistent.
    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_f1": best_f1,
            "patience_count": patience_count,
            "history": history,
            "rng_state": rng_state
        },
        LATEST_FILE
    )

    with open(
        HISTORY_FILE,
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
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 75)
print("LOADING BEST V2 MODEL")
print("=" * 75)

checkpoint = torch.load(
    BEST_FILE,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model"]
)


# ============================================================
# FINAL VALIDATION
# ============================================================

_, val_m, val_gates = evaluate(
    val_loader
)

print(
    f"Validation Accuracy : "
    f"{val_m['accuracy']:.6f}"
)

print(
    f"Validation Macro-F1 : "
    f"{val_m['macro_f1']:.6f}"
)


# ============================================================
# FINAL TEST
# ============================================================

_, test_m, test_gates = evaluate(
    test_loader
)

print("\n" + "=" * 75)
print("FINAL V2 TEST")
print("=" * 75)

print(
    f"Test Accuracy : "
    f"{test_m['accuracy']:.6f}"
)

print(
    f"Test Macro-F1 : "
    f"{test_m['macro_f1']:.6f}"
)


# ============================================================
# TEST GATE DIAGNOSTICS
# ============================================================

test_gate_mean = (
    test_gates
    .mean(dim=0)
    .numpy()
    .reshape(
        3,
        BRANCH_DIM
    )
    .mean(axis=1)
)

print(
    "\nFinal mean adaptive gates:"
)

print(
    f"  ResNet50    : "
    f"{test_gate_mean[0]:.6f}"
)

print(
    f"  VGG16       : "
    f"{test_gate_mean[1]:.6f}"
)

print(
    f"  InceptionV3 : "
    f"{test_gate_mean[2]:.6f}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "seed":
        SEED,

    "method":
        "Channel Attention + Adaptive Channel Fusion V2",

    "backbones": [
        "ResNet50",
        "VGG16",
        "InceptionV3"
    ],

    "branch_dimension":
        BRANCH_DIM,

    "fused_dimension":
        FUSED_DIM,

    "best_validation_macro_f1":
        best_f1,

    "validation_accuracy":
        val_m["accuracy"],

    "validation_macro_f1":
        val_m["macro_f1"],

    "test_accuracy":
        test_m["accuracy"],

    "test_macro_f1":
        test_m["macro_f1"],

    "test_class_f1": {
        CLASS_NAMES[i]:
        test_m["class_f1"][i]
        for i in range(NUM_CLASSES)
    },

    "mean_test_gates": {
        "ResNet50":
            float(test_gate_mean[0]),
        "VGG16":
            float(test_gate_mean[1]),
        "InceptionV3":
            float(test_gate_mean[2])
    }
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "v2_results.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ============================================================
# EXTRACT LEARNED FUSED FEATURES
# ============================================================

@torch.no_grad()
def extract_features(
    loader,
    split
):

    model.eval()

    features = []
    labels = []

    gates = []

    for r, v, i, y in loader:

        r = r.to(DEVICE)
        v = v.to(DEVICE)
        i = i.to(DEVICE)

        output = model(
            r,
            v,
            i
        )

        features.append(
            output["fused"]
            .float()
            .cpu()
        )

        labels.append(
            y
        )

        gates.append(
            output["gates"]
            .float()
            .cpu()
        )

    features = torch.cat(
        features
    )

    labels = torch.cat(
        labels
    )

    gates = torch.cat(
        gates
    )

    feature_file = os.path.join(
        FUSED_DIR,
        f"{split}_fused.pt"
    )

    gate_file = os.path.join(
        FUSED_DIR,
        f"{split}_gates.pt"
    )

    torch.save(
        {
            "features": features,
            "labels": labels,
            # Stable row positions in the original split feature tensors.
            "indices": torch.arange(len(labels), dtype=torch.long)
        },
        feature_file
    )

    torch.save(
        gates,
        gate_file
    )

    print(
        f"{split:<12}: "
        f"{tuple(features.shape)}"
    )

    return features


print("\n" + "=" * 75)
print("EXTRACTING V2 FUSED FEATURES")
print("=" * 75)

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


print("\n" + "=" * 75)
print("V2 COMPLETE")
print("=" * 75)

print(
    f"Best validation Macro-F1 : "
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
    "\nFeatures saved at:"
)

print(
    FUSED_DIR
)

print(
    "\nNEXT:"
)

print(
    "V2 fused features"
    " -> PCA TRAIN ONLY"
    " -> RBF-SVM"
)

print("=" * 75)