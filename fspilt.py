import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# =========================
# ⚙️ CONFIG
# =========================
DATASET_PATH = "dataset"          # original folders
OUTPUT_PATH = "dataset_split"     # output files
MAX_SAMPLES = 5_000_000          # total rows to use (adjust if needed)
CHUNK_SIZE = 200_000             # for memory safety


# =========================
# 🔍 DETECT LABEL COLUMN
# =========================
def detect_label(df):
    for col in df.columns:
        if col.lower() in ["label", "attack", "class", "target"]:
            return col
    return None


# =========================
# 📥 LOAD + SAMPLE DATA
# =========================
def load_data():
    dfs = []
    total_loaded = 0

    for root, _, files in os.walk(DATASET_PATH):
        for file in files:
            if not file.endswith(".csv"):
                continue

            path = os.path.join(root, file)
            print(f"📄 Reading: {file}")

            try:
                for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, low_memory=False):

                    label_col = detect_label(chunk)
                    if label_col is None:
                        continue

                    chunk["target"] = chunk[label_col]

                    # Clean
                    chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
                    chunk.fillna(chunk.median(numeric_only=True), inplace=True)

                    dfs.append(chunk)

                    total_loaded += len(chunk)

                    if total_loaded >= MAX_SAMPLES:
                        print("✅ Reached max sample limit")
                        return pd.concat(dfs, ignore_index=True)

            except Exception as e:
                print(f"❌ Error reading {file}: {e}")

    return pd.concat(dfs, ignore_index=True)


# =========================
# 🧹 PREPROCESS
# =========================
def preprocess(df):
    X = df.drop(columns=["target"]).select_dtypes(include=["number"])
    y = df["target"]

    return X, y


# =========================
# 🔀 STRATIFIED SPLIT
# =========================
def split_data(X, y):
    # Train (70%) + Temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        stratify=y,
        random_state=42
    )

    # Temp → Valid (15%) + Test (15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# =========================
# 💾 SAVE
# =========================
def save_split(X, y, name):
    df = X.copy()
    df["target"] = y

    os.makedirs(OUTPUT_PATH, exist_ok=True)
    path = os.path.join(OUTPUT_PATH, f"{name}.csv")

    df.to_csv(path, index=False)
    print(f"💾 Saved: {path}")


# =========================
# 🚀 MAIN
# =========================
def main():
    print("\n📥 Loading dataset...")
    df = load_data()

    print(f"\n📦 Total loaded samples: {len(df)}")

    X, y = preprocess(df)

    print("\n🔀 Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("\n📊 Split sizes:")
    print(f"Train: {len(X_train)}")
    print(f"Valid: {len(X_val)}")
    print(f"Test : {len(X_test)}")

    print("\n💾 Saving splits...")
    save_split(X_train, y_train, "train")
    save_split(X_val, y_val, "valid")
    save_split(X_test, y_test, "test")

    print("\n✅ DONE — SPLIT FIXED CORRECTLY")


if __name__ == "__main__":
    main()