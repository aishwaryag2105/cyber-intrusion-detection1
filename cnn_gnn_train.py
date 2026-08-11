import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader, TensorDataset


# =========================
# 📁 OUTPUT DIR
# =========================
OUTPUT_DIR = "after_gnn/cnn"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# ⚙ CONFIG
# =========================
EPOCHS = 80
BATCH_SIZE = 512
LR = 1e-3


# =========================
# 📥 LOAD DATA
# =========================
print("\n📥 Loading dataset...")

train_df = pd.read_csv("dataset_augmented/train.csv")
valid_df = pd.read_csv("dataset_augmented/valid.csv")
test_df  = pd.read_csv("dataset_augmented/test.csv")

print("Train:", train_df.shape)
print("Valid:", valid_df.shape)
print("Test :", test_df.shape)


# =========================
# ⚡ DROP BAD FEATURES
# =========================
DROP_COLS = ["time_start", "time_end"]

train_df = train_df.drop(columns=DROP_COLS, errors="ignore")
valid_df = valid_df.drop(columns=DROP_COLS, errors="ignore")
test_df  = test_df.drop(columns=DROP_COLS, errors="ignore")


# =========================
# 🧠 PREPROCESS
# =========================
def preprocess(df, scaler=None, fit=False):
    X = df.drop(columns=["target"])
    y = df["target"]

    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, scaler


X_train, y_train, scaler = preprocess(train_df, fit=True)
X_valid, y_valid, _ = preprocess(valid_df, scaler)
X_test,  y_test,  _ = preprocess(test_df, scaler)


# =========================
# 🔢 LABEL ENCODE
# =========================
classes = np.unique(y_train)
class_to_idx = {c: i for i, c in enumerate(classes)}

print("\n📊 Classes:", classes)

y_train = np.array([class_to_idx[i] for i in y_train])
y_valid = np.array([class_to_idx[i] for i in y_valid])
y_test  = np.array([class_to_idx[i] for i in y_test])


# =========================
# 📦 DATALOADER (FIXED)
# =========================
def make_loader(X, y, shuffle=True):
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,        # 🔥 FIX
        pin_memory=False      # 🔥 FIX
    )


train_loader = make_loader(X_train, y_train, True)
valid_loader = make_loader(X_valid, y_valid, False)
test_loader  = make_loader(X_test, y_test, False)


# =========================
# 🧠 MODEL
# =========================
class CNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN(X_train.shape[1], len(classes)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


# =========================
# 📊 TRACKING
# =========================
train_loss, val_loss = [], []
train_acc, val_acc = [], []


# =========================
# 🚀 TRAIN
# =========================
print("\n🚀 Training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_loss, correct = 0, 0

    for X, y in train_loader:
        X, y = X.to(device), y.to(device)

        out = model(X)
        loss = criterion(out, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (out.argmax(1) == y).sum().item()

    train_accuracy = correct / len(train_loader.dataset)

    # VALID
    model.eval()
    v_loss, v_correct = 0, 0

    with torch.no_grad():
        for X, y in valid_loader:
            X, y = X.to(device), y.to(device)

            out = model(X)
            loss = criterion(out, y)

            v_loss += loss.item()
            v_correct += (out.argmax(1) == y).sum().item()

    val_accuracy = v_correct / len(valid_loader.dataset)

    train_loss.append(total_loss)
    val_loss.append(v_loss)
    train_acc.append(train_accuracy)
    val_acc.append(val_accuracy)

    print(f"Epoch {epoch+1:03d} | Train Acc: {train_accuracy:.4f} | Val Acc: {val_accuracy:.4f}")


# =========================
# 🧪 TEST
# =========================
print("\n📊 TEST REPORT:\n")

model.eval()
all_preds, all_true = [], []

with torch.no_grad():
    for X, y in test_loader:
        X = X.to(device)
        out = model(X)

        all_preds.extend(out.argmax(1).cpu().numpy())
        all_true.extend(y.numpy())

print(classification_report(all_true, all_preds))


# =========================
# 💾 SAVE MODEL
# =========================
torch.save(model.state_dict(), f"{OUTPUT_DIR}/model.pth")

print("\n✅ DONE — No crash, stable training")