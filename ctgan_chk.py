import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

print("\n📥 Loading datasets...")

df_real = pd.read_csv("dataset_split/train.csv")
df_fake = pd.read_csv("ctgan/synthetic_other.csv")

# =========================
# 🔹 SEPARATE FEATURES
# =========================
real_num = df_real.drop(columns=["target"])
fake_num = df_fake.drop(columns=["target"])

# =========================
# 🔥 FIX 1: CLIP TO REAL RANGE
# =========================
print("\n🔧 Fixing ranges...")

for col in real_num.columns:
    min_val = real_num[col].min()
    max_val = real_num[col].max()

    fake_num[col] = fake_num[col].clip(min_val, max_val)

# =========================
# 🔥 FIX 2: REMOVE NEGATIVES WHERE INVALID
# =========================
print("🔧 Fixing invalid negatives...")

non_negative_cols = [
    "bytes_in", "bytes_out",
    "num_pkts_in", "num_pkts_out",
    "dest_port", "src_port",
    "duration"
]

for col in non_negative_cols:
    if col in fake_num.columns:
        fake_num[col] = fake_num[col].clip(lower=0)

# =========================
# 🔥 FIX 3: REMOVE EXTREME OUTLIERS
# =========================
print("🔧 Removing outliers (1%–99%)...")

for col in fake_num.columns:
    lower = real_num[col].quantile(0.01)
    upper = real_num[col].quantile(0.99)
    fake_num[col] = fake_num[col].clip(lower, upper)

# =========================
# 🔹 REBUILD DATAFRAME
# =========================
df_fake_fixed = fake_num.copy()
df_fake_fixed["target"] = "other"

# =========================
# 💾 SAVE FIXED DATA
# =========================
output_path = "ctgan/synthetic_other_fixed.csv"
df_fake_fixed.to_csv(output_path, index=False)

print(f"\n✅ Fixed synthetic data saved → {output_path}")


# ==========================================================
# 🔍 VERIFICATION STARTS HERE
# ==========================================================
print("\n============================")
print("🔍 RUNNING VERIFICATION")
print("============================")

# =========================
# BASIC INFO
# =========================
print("\n📊 BASIC INFO")
print("Real:", df_real.shape)
print("Fake:", df_fake_fixed.shape)


# =========================
# SCHEMA CHECK
# =========================
print("\n🧾 SCHEMA CHECK")

if list(df_real.columns) == list(df_fake_fixed.columns):
    print("✔ Columns match")
else:
    print("❌ Column mismatch")


# =========================
# MISSING / INF
# =========================
print("\n❗ MISSING / INF CHECK")

missing = df_fake_fixed.isna().sum().sum()
inf = np.isinf(df_fake_fixed.select_dtypes(include=[np.number])).sum().sum()

print("Missing:", missing)
print("Infinite:", inf)


# =========================
# TARGET CHECK
# =========================
print("\n🎯 TARGET CHECK")
print(df_fake_fixed["target"].value_counts())


# =========================
# RANGE CHECK
# =========================
print("\n📏 RANGE CHECK")

real_desc = real_num.describe()
fake_desc = fake_num.describe()

range_issues = 0

for col in real_num.columns:
    r_min, r_max = real_desc[col]["min"], real_desc[col]["max"]
    f_min, f_max = fake_desc[col]["min"], fake_desc[col]["max"]

    if f_min < r_min or f_max > r_max:
        print(f"⚠ Range issue in {col}")
        range_issues += 1

if range_issues == 0:
    print("✔ No range issues")


# =========================
# MEAN / STD
# =========================
print("\n📊 MEAN / STD DIFFERENCE")

mean_diff = (real_num.mean() - fake_num.mean()).abs().mean()
std_diff = (real_num.std() - fake_num.std()).abs().mean()

print(f"Mean diff: {mean_diff:.4f}")
print(f"Std diff : {std_diff:.4f}")


# =========================
# KS TEST
# =========================
print("\n🧪 KS TEST")

ks_scores = []

for col in real_num.columns[:10]:
    stat, _ = ks_2samp(real_num[col], fake_num[col])
    ks_scores.append(stat)
    print(f"{col}: {stat:.4f}")

print("Average KS:", np.mean(ks_scores))


# =========================
# DUPLICATES
# =========================
print("\n🔁 DUPLICATES")

duplicates = df_fake_fixed.duplicated().sum()
print("Duplicate rows:", duplicates)


# =========================
# SAMPLE DATA
# =========================
print("\n🔍 SAMPLE DATA")
print(df_fake_fixed.sample(5))


# =========================
# FINAL VERDICT
# =========================
print("\n============================")
print("🧠 FINAL VERDICT")
print("============================")

if (
    missing == 0
    and inf == 0
    and duplicates < 10
    and np.mean(ks_scores) < 0.25
):
    print("✅ SAFE TO USE")
else:
    print("⚠ NEEDS MORE FIXING")