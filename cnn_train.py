import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset


# =========================
# ⚙ CONFIG
# =========================
BATCH_SIZE = 2048
EPOCHS = 80
LR = 3e-4
PATIENCE = 10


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
print("\nClasses:", class_names)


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
# 🧠 CNN MODEL
# =========================
class CNNModel(nn.Module):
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
        x = self.fc(x)
        return x


# =========================
# ⚖ CLASS WEIGHTS (YOUR VALUES)
# =========================
class_weights = torch.tensor([0.4297, 0.6087, 1.9616], dtype=torch.float32)


# =========================
# ⚙ SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNNModel(X_train.shape[1], len(class_names)).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', patience=3, factor=0.5
)

loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))


# =========================
# 🚀 TRAINING
# =========================
best_val_acc = 0
patience_counter = 0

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

    # ------------------
    # VALIDATION
    # ------------------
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
    scheduler.step(val_acc)

    print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

    # ------------------
    # EARLY STOPPING
    # ------------------
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), "best_model.pth")
    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("⏹ Early stopping triggered")
        break


# =========================
# 📊 EVALUATION
# =========================
model.load_state_dict(torch.load("best_model.pth"))

def evaluate(loader, name):
    model.eval()
    preds_all, y_all = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            preds = model(xb).argmax(1).cpu()

            preds_all.extend(preds.numpy())
            y_all.extend(yb.numpy())

    print(f"\n📊 {name} REPORT:")
    print(classification_report(y_all, preds_all, target_names=class_names))


evaluate(val_loader, "VALIDATION")
evaluate(test_loader, "TEST")