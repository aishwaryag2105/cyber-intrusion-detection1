import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset


# =========================
# OUTPUT
# =========================
OUTPUT_DIR = "final_models"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# CONFIG
# =========================
EPOCHS = 80
BATCH_SIZE = 512
LR = 1e-3


# =========================
# LOAD DATA
# =========================
print("\n📥 Loading dataset...")

train_df = pd.read_csv("dataset_augmented/train.csv")
valid_df = pd.read_csv("dataset_augmented/valid.csv")
test_df  = pd.read_csv("dataset_augmented/test.csv")

print("Train:", train_df.shape)
print("Valid:", valid_df.shape)
print("Test :", test_df.shape)


# =========================
# DROP BAD FEATURES
# =========================
DROP_COLS = ["time_start", "time_end"]

train_df = train_df.drop(columns=DROP_COLS, errors="ignore")
valid_df = valid_df.drop(columns=DROP_COLS, errors="ignore")
test_df  = test_df.drop(columns=DROP_COLS, errors="ignore")


# =========================
# PREPROCESS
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
# ENCODE LABELS
# =========================
classes = np.unique(y_train)
class_to_idx = {c: i for i, c in enumerate(classes)}

print("\n📊 Classes:", classes)

y_train = np.array([class_to_idx[i] for i in y_train])
y_valid = np.array([class_to_idx[i] for i in y_valid])
y_test  = np.array([class_to_idx[i] for i in y_test])


# =========================
# DATALOADER
# =========================
def make_loader(X, y, shuffle=True):
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


train_loader = make_loader(X_train, y_train, True)
valid_loader = make_loader(X_valid, y_valid, False)
test_loader  = make_loader(X_test, y_test, False)


# =========================
# MODEL
# =========================
class MLP(nn.Module):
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
model = MLP(X_train.shape[1], len(classes)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


# =========================
# TRACKING
# =========================
train_loss, val_loss = [], []
train_acc, val_acc = [], []

best_acc = 0


# =========================
# TRAINING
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

    # ✅ FIXED LOSS
    avg_train_loss = total_loss / len(train_loader)
    train_accuracy = correct / len(train_loader.dataset)

    # VALIDATION
    model.eval()
    v_loss, v_correct = 0, 0

    with torch.no_grad():
        for X, y in valid_loader:
            X, y = X.to(device), y.to(device)

            out = model(X)
            loss = criterion(out, y)

            v_loss += loss.item()
            v_correct += (out.argmax(1) == y).sum().item()

    avg_val_loss = v_loss / len(valid_loader)
    val_accuracy = v_correct / len(valid_loader.dataset)

    train_loss.append(avg_train_loss)
    val_loss.append(avg_val_loss)
    train_acc.append(train_accuracy)
    val_acc.append(val_accuracy)

    # SAVE BEST MODEL
    if val_accuracy > best_acc:
        best_acc = val_accuracy
        torch.save(model.state_dict(), f"{OUTPUT_DIR}/best_model.pth")

    print(f"Epoch {epoch+1:03d} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.4f}")


# =========================
# GRAPHS
# =========================
plt.plot(train_loss, label="Train Loss")
plt.plot(val_loss, label="Val Loss")
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/loss.png")
plt.clf()

plt.plot(val_acc, label="Val Accuracy")
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/accuracy.png")
plt.clf()


# =========================
# EVALUATION FUNCTION
# =========================
def evaluate(loader, name):
    model.eval()
    preds, true = [], []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            out = model(X)

            preds.extend(out.argmax(1).cpu().numpy())
            true.extend(y.numpy())

    print(f"\n📊 {name} REPORT:\n")
    print(classification_report(true, preds))

    return true, preds


# =========================
# LOAD BEST MODEL
# =========================
model.load_state_dict(torch.load(f"{OUTPUT_DIR}/best_model.pth"))


# =========================
# REPORTS
# =========================
train_true, train_preds = evaluate(train_loader, "TRAIN")
valid_true, valid_preds = evaluate(valid_loader, "VALIDATION")
test_true, test_preds   = evaluate(test_loader, "TEST")


# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(test_true, test_preds)

plt.imshow(cm)
plt.colorbar()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
plt.clf()


# =========================
# PRECISION / RECALL GRAPH
# =========================
precision, recall, _, _ = precision_recall_fscore_support(test_true, test_preds)

x = np.arange(len(classes))

plt.bar(x - 0.2, precision, 0.4)
plt.bar(x + 0.2, recall, 0.4)

plt.xticks(x, classes)
plt.savefig(f"{OUTPUT_DIR}/precision_recall.png")
plt.clf()


# =========================
# SAVE FINAL MODEL
# =========================
torch.save(model.state_dict(), f"{OUTPUT_DIR}/final_model.pth")

print("\n✅ DONE — Loss fixed + full reports + models saved")