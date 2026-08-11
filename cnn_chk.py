import pandas as pd
import numpy as np
import torch

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import classification_report


# =========================
# 📥 LOAD DATA
# =========================
def load_data():
    train = pd.read_csv("dataset_split/train.csv")
    valid = pd.read_csv("dataset_split/valid.csv")
    test  = pd.read_csv("dataset_split/test.csv")
    return train, valid, test


# =========================
# 🧹 PREPROCESS
# =========================
def preprocess(df):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    X = df.drop(columns=["target"]).select_dtypes(include=["number"])
    y = df["target"]

    return X, y


# =========================
# 🧠 MODEL
# =========================
class Model(torch.nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# =========================
# 🚀 MAIN
# =========================
def main():
    train_df, val_df, test_df = load_data()

    # Preprocess
    X_train, y_train = preprocess(train_df)
    X_val, y_val     = preprocess(val_df)
    X_test, y_test   = preprocess(test_df)

    # Encode labels
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train)
    y_val   = encoder.transform(y_val)
    y_test  = encoder.transform(y_test)

    class_names = encoder.classes_

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # Feature selection
    selector = VarianceThreshold(0.001)
    X_train = selector.fit_transform(X_train)
    X_val   = selector.transform(X_val)
    X_test  = selector.transform(X_test)

    print(f"\nFeatures: {X_train.shape[1]}")
    print(f"Classes: {list(class_names)}")

    # Convert to tensor
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # Model
    model = Model(X_train.shape[1], len(class_names))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    loss_fn = torch.nn.CrossEntropyLoss()

    # =========================
    # TRAIN
    # =========================
    print("\n🚀 Training...")
    for epoch in range(10):
        model.train()

        optimizer.zero_grad()
        out = model(X_train)
        loss = loss_fn(out, y_train)
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(X_val)
            val_pred = val_out.argmax(1)
            val_acc = (val_pred == y_val).float().mean()

        print(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | Val Acc: {val_acc:.4f}")

    # =========================
    # EVALUATION
    # =========================
    print("\n📊 VALIDATION REPORT:")
    val_pred = model(X_val).argmax(1)
    val_report = classification_report(y_val, val_pred, target_names=class_names, output_dict=True)
    print(classification_report(y_val, val_pred, target_names=class_names))

    print("\n📊 TEST REPORT:")
    test_pred = model(X_test).argmax(1)
    print(classification_report(y_test, test_pred, target_names=class_names))

    # =========================
    # 🧠 ANALYSIS LOGIC
    # =========================
    print("\n🔍 ANALYSIS:")

    weak_classes = []
    for cls in class_names:
        recall = val_report[cls]["recall"]

        if recall < 0.6:
            weak_classes.append(cls)

    if len(weak_classes) == 0:
        print("✅ Model is balanced — no need for focal loss or class weights.")

    else:
        print(f"⚠ Weak classes detected: {weak_classes}")

        # Check imbalance severity
        counts = np.bincount(y_train.numpy())
        ratio = max(counts) / min(counts)

        print(f"Class imbalance ratio: {ratio:.2f}")

        if ratio > 5:
            print("👉 Suggestion: Use Focal Loss (high imbalance)")
        elif ratio > 2:
            print("👉 Suggestion: Try Class Weights")
        else:
            print("👉 Suggestion: Minor tuning (model capacity)")

    print("\n✅ DONE")


if __name__ == "__main__":
    main()