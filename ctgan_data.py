import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ctgan import CTGAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# =========================
# 📁 OUTPUT FOLDER
# =========================
OUTPUT_DIR = "ctgan"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# 📥 LOAD DATA
# =========================
df = pd.read_csv("dataset_split/train.csv")

# focus on minority class
df = df[df["target"] == "other"].copy()

# keep numeric features
X = df.drop(columns=["target"])
feature_names = X.columns


# =========================
# 🚀 TRAIN CTGAN
# =========================
print("\n🚀 Training CTGAN...")

ctgan = CTGAN(
    epochs=50,        # you can increase later
    batch_size=500,
    verbose=True
)

ctgan.fit(X)

print("✅ CTGAN training complete")


# =========================
# 🧪 GENERATE SYNTHETIC DATA
# =========================
print("\n⚡ Generating synthetic data...")

SYNTHETIC_SAMPLES = 150000

synthetic = ctgan.sample(SYNTHETIC_SAMPLES)

df_fake = synthetic.copy()
df_fake["target"] = "other"

df_fake.to_csv(f"{OUTPUT_DIR}/synthetic_other.csv", index=False)

print("✅ Synthetic data saved")


# =========================
# 📊 HISTOGRAMS
# =========================
print("\n📊 Generating histograms...")

real_sample = X.sample(10000)
fake_sample = df_fake.drop(columns=["target"]).sample(10000)

for col in feature_names[:5]:
    plt.figure()
    plt.hist(real_sample[col], bins=50, alpha=0.5, label="Real")
    plt.hist(fake_sample[col], bins=50, alpha=0.5, label="Fake")
    plt.legend()
    plt.title(col)
    plt.savefig(f"{OUTPUT_DIR}/dist_{col}.png")
    plt.clf()


# =========================
# 📉 PCA
# =========================
print("📉 PCA...")

real_sample = X.sample(5000)
fake_sample = df_fake.drop(columns=["target"]).sample(5000)

combined = pd.concat([real_sample, fake_sample], ignore_index=True)

pca = PCA(n_components=2)
reduced = pca.fit_transform(combined)

plt.figure()
plt.scatter(reduced[:5000, 0], reduced[:5000, 1], alpha=0.5, label="Real")
plt.scatter(reduced[5000:, 0], reduced[5000:, 1], alpha=0.5, label="Fake")
plt.legend()
plt.title("PCA Real vs Fake")
plt.savefig(f"{OUTPUT_DIR}/pca.png")
plt.clf()


# =========================
# 📉 TSNE
# =========================
print("📉 TSNE...")

sampled = combined.sample(2000)

tsne = TSNE(n_components=2, perplexity=30)
reduced = tsne.fit_transform(sampled)

plt.figure()
plt.scatter(reduced[:1000, 0], reduced[:1000, 1], alpha=0.5, label="Real")
plt.scatter(reduced[1000:, 0], reduced[1000:, 1], alpha=0.5, label="Fake")
plt.legend()
plt.title("TSNE Real vs Fake")
plt.savefig(f"{OUTPUT_DIR}/tsne.png")
plt.clf()


print("\n✅ CTGAN pipeline completed")
print(f"📁 Outputs saved in: {OUTPUT_DIR}/")