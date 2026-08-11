import os
import pandas as pd

print("\n📥 Loading datasets...")

# =========================
# LOAD DATA
# =========================
train_df = pd.read_csv("dataset_split/train.csv")
valid_df = pd.read_csv("dataset_split/valid.csv")
test_df  = pd.read_csv("dataset_split/test.csv")

synthetic_df = pd.read_csv("ctgan/synthetic_other_fixed.csv")


# =========================
# 📊 ORIGINAL DISTRIBUTION
# =========================
print("\n📊 ORIGINAL DISTRIBUTION:")
counts = train_df["target"].value_counts()
print(counts)

max_count = counts.max()


# =========================
# 🔀 BALANCE EACH CLASS
# =========================
balanced_parts = []

for cls in counts.index:
    cls_df = train_df[train_df["target"] == cls]
    current = len(cls_df)

    print(f"\nClass: {cls}")
    print(f"Current: {current} | Target: {max_count}")

    if current < max_count:
        needed = max_count - current

        # ONLY for "other" we use synthetic
        if cls == "other":
            synth_sample = synthetic_df.sample(min(needed, len(synthetic_df)))
            cls_df = pd.concat([cls_df, synth_sample], ignore_index=True)
            print(f"Added synthetic: {len(synth_sample)}")

        else:
            # Oversample real data (safe duplication)
            extra = cls_df.sample(needed, replace=True)
            cls_df = pd.concat([cls_df, extra], ignore_index=True)
            print(f"Oversampled real: {len(extra)}")

    balanced_parts.append(cls_df)


# =========================
# 🔥 FINAL MERGE
# =========================
train_balanced = pd.concat(balanced_parts, ignore_index=True)


# =========================
# 🔀 SHUFFLE (IMPORTANT)
# =========================
train_balanced = train_balanced.sample(frac=1).reset_index(drop=True)


# =========================
# 📊 FINAL DISTRIBUTION
# =========================
print("\n📊 FINAL DISTRIBUTION:")
print(train_balanced["target"].value_counts())


# =========================
# 💾 SAVE NEW DATASET
# =========================
OUTPUT_DIR = "dataset_augmented"
os.makedirs(OUTPUT_DIR, exist_ok=True)

train_balanced.to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
valid_df.to_csv(f"{OUTPUT_DIR}/valid.csv", index=False)
test_df.to_csv(f"{OUTPUT_DIR}/test.csv", index=False)

print("\n✅ Fully balanced dataset saved → dataset_augmented/")