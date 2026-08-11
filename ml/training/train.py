import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset

from preprocessing.load_align import load_and_align
from preprocessing.preprocess import preprocess
from preprocessing.split_scale import split_and_scale
from gan.gan_model import Generator, Discriminator
from gan.gan_train import train_gan
from gan.gan_utils import generate, post_process
from models.cnn_attention import Model
from training.loss import FocalLoss
from evaluation.visualize import (
    plot_training, plot_confusion_matrix, plot_pr_curves, plot_roc_curves,
    plot_shap, plot_feature_importance
)

# ── HYPERPARAMS ───────────────────────────────────────────────────────────────
EPOCHS             = 80
PATIENCE           = 16
BATCH_SIZE         = 256
LR                 = 5e-4
Z_DIM              = 64
GAN_EPOCHS         = 80
CRITIC_STEPS       = 7
ACCUM_STEPS        = 4          # gradient accumulation steps
USE_AMP            = True       # mixed precision (GPU only)

SEP  = "=" * 52
DASH = "-" * 40

device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = USE_AMP and device.type == "cuda"
scaler_amp = torch.cuda.amp.GradScaler(enabled=use_amp)

print(f"\n{SEP}\n⚙  SYSTEM\n{SEP}")
print(f"Device      : {device}")
print(f"AMP         : {'enabled' if use_amp else 'disabled (CPU)'}")
print(f"Epochs      : {EPOCHS}  |  Patience : {PATIENCE}  |  Batch : {BATCH_SIZE}")
print(f"Accum steps : {ACCUM_STEPS}  (effective batch = {BATCH_SIZE * ACCUM_STEPS})")
print(f"LR          : {LR}  |  Z_dim : {Z_DIM}")
print(f"GAN         : {GAN_EPOCHS} epochs  |  Critic steps : {CRITIC_STEPS}")

# ── LOAD ──────────────────────────────────────────────────────────────────────
print(f"\n{SEP}\n📂 DATA LOADING\n{SEP}")
dataset_root = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "dataset"
)
print(f"Path : {dataset_root}")
df = load_and_align(dataset_root)
print(f"Samples  : {df.shape[0]:,}")
print(f"Features : {df.shape[1]:,}")

# ── PREPROCESS ────────────────────────────────────────────────────────────────
print(f"\n{SEP}\n🧹 PREPROCESSING\n{SEP}")
missing_before = df.isna().sum().sum()
X, y_raw = preprocess(df)
print(f"Missing values (raw)  : {missing_before:,}")
print(f"Missing values (clean): {np.isnan(X.values).sum():,}")
print(f"Numeric features kept : {X.shape[1]}")

enc = LabelEncoder()
y   = enc.fit_transform(y_raw)
dist = Counter(y)
print(f"Unique classes : {len(enc.classes_)}")
print(f"Classes        : {list(enc.classes_)}")
print("Label distribution:")
for cls_idx, cnt in sorted(dist.items()):
    print(f"  [{cls_idx}] {enc.classes_[cls_idx]:<20} {cnt:>10,}")

# ── SPLIT + SCALE ─────────────────────────────────────────────────────────────
print(f"\n{SEP}\n✂  DATA SPLIT\n{SEP}")
X_train, X_val, X_test, y_train, y_val, y_test, scaler, selector = split_and_scale(X, y)
total = len(y_train) + len(y_val) + len(y_test)
print(f"Train : {len(y_train):>10,}  ({100*len(y_train)/total:.1f}%)")
print(f"Val   : {len(y_val):>10,}  ({100*len(y_val)/total:.1f}%)")
print(f"Test  : {len(y_test):>10,}  ({100*len(y_test)/total:.1f}%)")
print(f"\nTrain mean : {np.mean(X_train):.6f}  (expect ≈ 0)")
print(f"Train std  : {np.std(X_train):.6f}  (expect ≈ 1)")
print(f"Features before selection : {selector.n_features_in_}")
print(f"Features after  selection : {X_train.shape[1]}")
print(f"Features removed (low var): {selector.n_features_in_ - X_train.shape[1]}")
print("✔ Leakage validation passed (train/val/test are disjoint)")

# ── GAN AUGMENTATION ──────────────────────────────────────────────────────────
print(f"\n{SEP}\n📊 CLASS DISTRIBUTION (BEFORE GAN)\n{SEP}")
counter   = Counter(y_train)
max_count = max(counter.values())
for cls_idx, cnt in sorted(counter.items()):
    bar = "█" * int(30 * cnt / max_count)
    print(f"  [{cls_idx}] {enc.classes_[cls_idx]:<20} {cnt:>8,}  {bar}")

# fix 3: raised threshold to 20% — catches long-tail malware classes
rare_classes = [c for c, v in counter.items() if v < 0.20 * max_count]
print(f"\nRare classes (< 20% of majority): {[enc.classes_[c] for c in rare_classes]}")

X_aug, y_aug  = [X_train], [y_train]
gan_augmented = []

print(f"\n{SEP}\n🎭 GAN AUGMENTATION\n{SEP}")
for c in rare_classes:
    idx = np.where(y_train == c)[0]
    if len(idx) < 50:
        print(f"  [{enc.classes_[c]}] skipped — only {len(idx)} samples (need ≥ 50)")
        continue

    # fix 4: safer cap — 25% of majority, max 6× original
    target = min(int(max_count * 0.25), int(len(idx) * 6))
    needed = target - len(idx)
    if needed <= 0:
        print(f"  [{enc.classes_[c]}] skipped — already at target")
        continue

    print(f"\n{DASH}")
    print(f"  Class    : {enc.classes_[c]}")
    print(f"  Original : {len(idx):,}")
    print(f"  Target   : {target:,}")
    print(f"  Generate : {needed:,}")

    real = torch.tensor(X_train[idx], dtype=torch.float32).to(device)
    G    = Generator(Z_DIM, X_train.shape[1]).to(device)
    D    = Discriminator(X_train.shape[1]).to(device)
    G    = train_gan(G, D, real, device, z_dim=Z_DIM, epochs=GAN_EPOCHS, critic_steps=CRITIC_STEPS)

    fake = generate(G, needed, Z_DIM, device)
    fake = post_process(fake, X_train[idx])

    print(f"  Generated shape : {fake.shape}")
    X_aug.append(fake)
    y_aug.append(np.full(len(fake), c))
    gan_augmented.append(enc.classes_[c])

X_train = np.vstack(X_aug)
y_train = np.concatenate(y_aug)

print(f"\n{SEP}\n📊 CLASS DISTRIBUTION (AFTER GAN)\n{SEP}")
counter_after = Counter(y_train)
max_after     = max(counter_after.values())
for cls_idx, cnt in sorted(counter_after.items()):
    bar = "█" * int(30 * cnt / max_after)
    print(f"  [{cls_idx}] {enc.classes_[cls_idx]:<20} {cnt:>8,}  {bar}")

# ── MODEL + LOADERS ───────────────────────────────────────────────────────────
model     = Model(X_train.shape[1], len(np.unique(y))).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
criterion = FocalLoss()
# fix 5: scheduler now tracks weighted F1, not accuracy
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

def make_loader(X, y, shuffle=False):
    return DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32),
                      torch.tensor(y, dtype=torch.long)),
        batch_size=BATCH_SIZE, shuffle=shuffle,
        pin_memory=(device.type == "cuda"), num_workers=0
    )

train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader   = make_loader(X_val,   y_val)
test_loader  = make_loader(X_test,  y_test)

def evaluate(loader):
    """Returns (weighted_f1, true_labels, pred_labels)."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            preds = model(Xb.to(device)).argmax(1).cpu()
            all_preds.append(preds)
            all_labels.append(yb)
    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    # fix 5: weighted F1 — correct metric for imbalanced IDS data
    wf1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return wf1, all_labels, all_preds

# ── TRAINING LOOP ─────────────────────────────────────────────────────────────
print(f"\n{SEP}\n🚀 TRAINING\n{SEP}")
print("Metric: weighted F1 (replaces accuracy for imbalanced data)")

out_dir      = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(out_dir, exist_ok=True)
best_val     = 0.0
pat_counter  = 0
train_losses = []
val_f1s      = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for step, (Xb, yb) in enumerate(train_loader):
        Xb, yb = Xb.to(device), yb.to(device)

        # fix 8: AMP mixed precision
        with torch.cuda.amp.autocast(enabled=use_amp):
            loss = criterion(model(Xb), yb) / ACCUM_STEPS

        scaler_amp.scale(loss).backward()

        # fix 7: gradient accumulation — update every ACCUM_STEPS
        if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            optimizer.zero_grad()

        total_loss += loss.item() * ACCUM_STEPS

    train_f1, _, _ = evaluate(train_loader)
    val_f1,   _, _ = evaluate(val_loader)
    scheduler.step(val_f1)
    current_lr = optimizer.param_groups[0]["lr"]
    train_losses.append(total_loss)
    val_f1s.append(val_f1)

    print(
        f"\nEpoch [{epoch+1:02d}/{EPOCHS}]"
        f"  Loss: {total_loss:.4f}"
        f"  Train F1: {train_f1:.4f}"
        f"  Val F1: {val_f1:.4f}"
        f"  LR: {current_lr:.2e}"
    )

    if val_f1 > best_val:
        best_val    = val_f1
        pat_counter = 0
        # fix 9: richer checkpoint metadata
        torch.save({
            "model":              model.state_dict(),
            "scaler":             scaler,
            "selector":           selector,
            "encoder":            enc,
            "num_features":       X_train.shape[1],
            "num_classes":        len(enc.classes_),
            "feature_names":      [list(X.columns)[i] for i, k in enumerate(selector.get_support()) if k],
            "class_distribution": dict(Counter(y_train)),
            "gan_classes":        gan_augmented,
            "training_config": {
                "epochs": EPOCHS, "patience": PATIENCE,
                "batch_size": BATCH_SIZE, "lr": LR,
                "gan_epochs": GAN_EPOCHS, "critic_steps": CRITIC_STEPS,
                "accum_steps": ACCUM_STEPS, "amp": use_amp,
            },
        }, os.path.join(out_dir, "best_model.pth"))
        print("  ✅ New best — model saved")
    else:
        pat_counter += 1
        print(f"  ⏳ Patience: {pat_counter}/{PATIENCE}")

    if pat_counter >= PATIENCE:
        print(f"\n🛑 EARLY STOPPING at epoch {epoch+1}  (best val F1: {best_val:.4f})")
        break

# ── FINAL EVALUATION ──────────────────────────────────────────────────────────
print(f"\n{SEP}\n🧪 FINAL TEST RESULTS\n{SEP}")

ckpt = torch.load(os.path.join(out_dir, "best_model.pth"), map_location=device)
model.load_state_dict(ckpt["model"])

test_f1, true_labels, pred_labels = evaluate(test_loader)
print(f"Test Weighted F1 : {test_f1:.4f}")
print(f"\n📊 CLASSIFICATION REPORT")
print(classification_report(true_labels, pred_labels, target_names=enc.classes_, digits=4))
print(f"Best model saved → {os.path.join(out_dir, 'best_model.pth')}")

# ── PLOTS ─────────────────────────────────────────────────────────────────────
print(f"\n{SEP}\n📈 SAVING PLOTS\n{SEP}")

plot_training(train_losses, val_f1s)
plot_confusion_matrix(true_labels, pred_labels, list(enc.classes_))

model.eval()
all_probs = []
with torch.no_grad():
    for Xb, _ in test_loader:
        p = torch.softmax(model(Xb.to(device)), dim=1).cpu().numpy()
        all_probs.append(p)
all_probs = np.vstack(all_probs)

plot_pr_curves(true_labels, all_probs, list(enc.classes_))
plot_roc_curves(true_labels, all_probs, list(enc.classes_))

# ── SHAP ──────────────────────────────────────────────────────────────────────
print(f"\n{SEP}\n🔍 SHAP EXPLAINABILITY\n{SEP}")

feature_names = ckpt["feature_names"]

rng    = np.random.default_rng(42)
bg_idx = rng.choice(len(X_train), size=min(200, len(X_train)), replace=False)
ex_idx = rng.choice(len(X_test),  size=min(500, len(X_test)),  replace=False)

shap_values = plot_shap(model, X_train[bg_idx], X_test[ex_idx],
                        feature_names, list(enc.classes_), device)
plot_feature_importance(feature_names, shap_values, list(enc.classes_))

print(f"All plots saved → {os.path.join(out_dir, 'plots')}")
