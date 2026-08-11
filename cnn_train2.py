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
# ⚙ CONFIG
# =========================
BATCH_SIZE = 2048
EPOCHS = 80
LR = 1e-4


# =========================
# 📥 LOAD DATA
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
# 🔤 ENCODE
# =========================
encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train)
y_val   = encoder.transform(y_val)
y_test  = encoder.transform(y_test)

class_names = encoder.classes_


# =========================
# 📊 SCALE
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)


# =========================
# 🔄 TENSORS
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
# ⚖ UPDATED CLASS WEIGHTS
# =========================
class_weights = torch.tensor([0.4297, 0.6087, 2.5], dtype=torch.float32)


# =========================
# 🧠 FOCAL LOSS
# =========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=alpha)

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma) * ce_loss


# =========================
# 🧠 ATTENTION
# =========================
class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        weights = self.attn(x)
        return x * weights


# =========================
# 🧠 MODEL
# =========================
class ImprovedCNN(nn.Module):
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

        self.attn = Attention(128)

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
        x = self.attn(x)
        return self.fc(x)


# =========================
# ⚙ SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ImprovedCNN(X_train.shape[1], len(class_names)).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

loss_fn = FocalLoss(alpha=class_weights.to(device), gamma=3)


# =========================
# 🚀 TRAIN
# =========================
train_losses = []
val_accuracies = []

print("\n🚀 Training...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        outputs = model(xb)
        loss = loss_fn(outputs, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)

    # validation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(1)

            correct += (preds == yb).sum().item()
            total += yb.size(0)

    val_acc = correct / total
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")


# =========================
# 📊 SAVE GRAPHS
# =========================
plt.figure()
plt.plot(train_losses)
plt.title("Loss Curve")
plt.savefig("loss_curve.png")

plt.figure()
plt.plot(val_accuracies)
plt.title("Accuracy Curve")
plt.savefig("accuracy_curve.png")


# =========================
# 📊 FINAL EVALUATION
# =========================
def evaluate(loader):
    model.eval()
    preds_all, y_all = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            preds = model(xb).argmax(1).cpu()

            preds_all.extend(preds.numpy())
            y_all.extend(yb.numpy())

    return np.array(y_all), np.array(preds_all)


y_true, y_pred = evaluate(test_loader)

print("\n📊 TEST REPORT:")
print(classification_report(y_true, y_pred, target_names=class_names))