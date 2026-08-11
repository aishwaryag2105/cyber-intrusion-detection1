import os
import pandas as pd
import numpy as np


def analyze_split(split_path):
    print(f"\n{'='*60}")
    print(f"📂 ANALYZING: {split_path}")
    print(f"{'='*60}")

    total_rows = 0
    class_counts = {}
    all_columns = set()

    for class_name in os.listdir(split_path):
        class_path = os.path.join(split_path, class_name)

        if not os.path.isdir(class_path):
            continue

        class_total = 0

        for file in os.listdir(class_path):
            if not file.endswith(".csv"):
                continue

            file_path = os.path.join(class_path, file)

            try:
                df = pd.read_csv(file_path, low_memory=False)

                # Detect label column
                label_col = None
                for col in df.columns:
                    if col.lower() in ["label", "attack", "class", "target"]:
                        label_col = col
                        break

                if label_col is None:
                    continue

                rows = len(df)
                class_total += rows
                total_rows += rows

                all_columns.update(df.columns)

            except Exception as e:
                print(f"❌ Error reading {file}: {e}")

        class_counts[class_name] = class_total

    # Print results
    print("\n📊 CLASS DISTRIBUTION:")
    for cls, count in class_counts.items():
        print(f"{cls:<15} : {count}")

    print(f"\n📦 TOTAL SAMPLES: {total_rows}")
    print(f"🧩 TOTAL FEATURES (raw): {len(all_columns)}")


def check_missing_and_types(sample_path):
    print(f"\n{'='*60}")
    print("🔍 SAMPLE DATA CHECK")
    print(f"{'='*60}")

    df = pd.read_csv(sample_path, low_memory=False)

    print("\n🧾 COLUMN TYPES:")
    print(df.dtypes)

    print("\n❗ MISSING VALUES:")
    print(df.isna().sum())

    print("\n📊 BASIC STATS:")
    print(df.describe())


# =========================
# 🚀 RUN ANALYSIS
# =========================

base_path = "dataset_split"

analyze_split(os.path.join(base_path, "train"))
analyze_split(os.path.join(base_path, "valid"))
analyze_split(os.path.join(base_path, "test"))

# Optional: check one sample file
sample_file = None
for root, _, files in os.walk(base_path):
    for f in files:
        if f.endswith(".csv"):
            sample_file = os.path.join(root, f)
            break
    if sample_file:
        break

if sample_file:
    check_missing_and_types(sample_file)