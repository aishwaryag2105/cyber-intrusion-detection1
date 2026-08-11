import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    auc
)
from torch.utils.data import DataLoader, TensorDataset


# =========================
# CONFIG
# =========================
BATCH_SIZE = 2048
EPOCHS = 80
LR = 1e-4


# =========================
# LOAD
# =========================
train_df = pd.read_csv("dataset_split/train.csv")
val_df   = pd.read_csv("dataset_split/valid.csv")
test_df  = pd.read_csv("dataset_split/test.csv")


def preprocess(df):
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    X = df.drop(columns=["target"]).select_dtypes(include=["number"])
    y = df["target"]
    return X, y


X_train, y_train = preprocess(train_df)
X_val, y_val     = preprocess(val_df)
X_test, y_test   = preprocess(test_df)


# =========================
# ENCODE
# =========================
encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train)
y_val   = encoder.transform(y_val)
y_test  = encoder.transform(y_test)

class_names = encoder.classes_


# =========================
# SCALE
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)


# =========================
# TENSORS
# =========================
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val   = torch.tensor(X_val, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val   = torch.tensor(y_val, dtype=torch.long)
y_test  = torch.tensor(y_test, dtype=torch.long)


train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE)
test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE)


# =========================
# WEIGHTS
# =========================
class_weights = torch.tensor([0.43, 0.61, 2.1], dtype=torch.float32)


# =========================
# LOSS
# =========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=alpha)

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma) * ce_loss


# =========================
# MODEL
# =========================
class Model(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.fc = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.squeeze(-1)
        return self.fc(x)


# =========================
# SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Model(X_train.shape[1], len(class_names)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
loss_fn = FocalLoss(alpha=class_weights.to(device), gamma=2)


# =========================
# TRACK
# =========================
train_losses, val_losses = [], []
train_accs, val_accs = [], []


# =========================
# TRAIN
# =========================
for epoch in range(EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = out.argmax(1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

    train_losses.append(total_loss / len(train_loader))
    train_accs.append(correct / total)

    # VALIDATION
    model.eval()
    val_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)

            val_loss += loss_fn(out, yb).item()
            preds = out.argmax(1)

            correct += (preds == yb).sum().item()
            total += yb.size(0)

    val_losses.append(val_loss / len(val_loader))
    val_accs.append(correct / total)

    print(f"Epoch {epoch+1} | TLoss {train_losses[-1]:.4f} | VLoss {val_losses[-1]:.4f} | TAcc {train_accs[-1]:.4f} | VAcc {val_accs[-1]:.4f}")


# =========================
# EVALUATE FUNCTION
# =========================
def evaluate(loader, name):
    model.eval()
    preds_all, y_all, probs_all = [], [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)

            probs = torch.softmax(out, dim=1).cpu().numpy()
            preds = out.argmax(1).cpu().numpy()

            preds_all.extend(preds)
            y_all.extend(yb.numpy())
            probs_all.extend(probs)

    print(f"\n📊 {name} REPORT:")
    print(classification_report(y_all, preds_all, target_names=class_names))

    return np.array(y_all), np.array(preds_all), np.array(probs_all)


# =========================
# PRINT ALL REPORTS
# =========================
y_train_true, y_train_pred, _ = evaluate(train_loader, "TRAIN")
y_val_true, y_val_pred, _ = evaluate(val_loader, "VALIDATION")
y_test_true, y_test_pred, y_prob = evaluate(test_loader, "TEST")


# =========================
# SAVE GRAPHS
# =========================
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.savefig("loss_curve.png")
plt.clf()

plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.legend()
plt.savefig("accuracy_curve.png")
plt.clf()


# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test_true, y_test_pred)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot()
plt.savefig("confusion_matrix.png")
plt.clf()


# =========================
# PR CURVE
# =========================
y_bin = label_binarize(y_test_true, classes=[0,1,2])

for i in range(len(class_names)):
    p, r, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
    plt.plot(r, p, label=class_names[i])

plt.legend()
plt.savefig("pr_curve.png")
plt.clf()


# =========================
# ROC CURVE
# =========================
for i in range(len(class_names)):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
    plt.plot(fpr, tpr, label=class_names[i])

plt.legend()
plt.savefig("roc_curve.png")
plt.clf()