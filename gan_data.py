import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, TensorDataset


# =========================
# 📁 OUTPUT FOLDER
# =========================
OUTPUT_DIR = "gnn"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# ⚙ CONFIG
# =========================
BATCH_SIZE = 512
EPOCHS = 80
LR = 2e-5
NOISE_DIM = 64
SYNTHETIC_SAMPLES = 150000


# =========================
# 📥 LOAD DATA
# =========================
df = pd.read_csv("dataset_split/train.csv")
df = df[df["target"] == "other"]

X = df.drop(columns=["target"]).select_dtypes(include=["number"])


# =========================
# 🔥 OUTLIER HANDLING
# =========================
X = X.clip(lower=X.quantile(0.01), upper=X.quantile(0.99), axis=1)


# =========================
# 📊 SCALING (CRITICAL)
# =========================
scaler = MinMaxScaler(feature_range=(-1, 1))
X_scaled = scaler.fit_transform(X)

X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

loader = DataLoader(TensorDataset(X_tensor), batch_size=BATCH_SIZE, shuffle=True)


# =========================
# 🧠 GENERATOR (IMPROVED)
# =========================
class Generator(nn.Module):
    def __init__(self, noise_dim, feature_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, feature_dim),
            nn.Tanh()  # 🔥 important
        )

    def forward(self, z):
        return self.net(z)


# =========================
# 🧠 DISCRIMINATOR (IMPROVED)
# =========================
class Discriminator(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# =========================
# ⚙ SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

feature_dim = X_tensor.shape[1]

G = Generator(NOISE_DIM, feature_dim).to(device)
D = Discriminator(feature_dim).to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))

loss_fn = nn.BCELoss()


# =========================
# 📊 TRACK LOSSES
# =========================
d_losses, g_losses = [], []


# =========================
# 🚀 TRAIN GAN
# =========================
print("\n🚀 Training Improved GAN...")

for epoch in range(EPOCHS):
    for (real_batch,) in loader:
        real = real_batch.to(device)
        batch_size = real.size(0)

        # ---- Train D ----
        z = torch.randn(batch_size, NOISE_DIM).to(device)
        fake = G(z)

        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)

        loss_D = loss_fn(D(real), real_labels) + loss_fn(D(fake.detach()), fake_labels)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ---- Train G ----
        z = torch.randn(batch_size, NOISE_DIM).to(device)
        fake = G(z)

        loss_G = loss_fn(D(fake), real_labels)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    d_losses.append(loss_D.item())
    g_losses.append(loss_G.item())

    print(f"Epoch {epoch+1:03d} | D: {loss_D.item():.4f} | G: {loss_G.item():.4f}")


# =========================
# 📈 LOSS CURVE
# =========================
plt.plot(d_losses, label="D Loss")
plt.plot(g_losses, label="G Loss")
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/loss.png")
plt.clf()


# =========================
# 💾 SAVE MODEL
# =========================
torch.save(G.state_dict(), f"{OUTPUT_DIR}/generator.pth")


# =========================
# 🧪 GENERATE DATA
# =========================
G.eval()

z = torch.randn(SYNTHETIC_SAMPLES, NOISE_DIM).to(device)
synthetic = G(z).detach().cpu().numpy()

synthetic = scaler.inverse_transform(synthetic)

df_fake = pd.DataFrame(synthetic, columns=X.columns)
df_fake["target"] = "other"

df_fake.to_csv(f"{OUTPUT_DIR}/synthetic_other.csv", index=False)


# =========================
# 📉 PCA CHECK
# =========================
real_sample = X.sample(5000)
fake_sample = df_fake.drop(columns=["target"]).sample(5000)

combined = pd.concat([real_sample, fake_sample])

pca = PCA(n_components=2)
reduced = pca.fit_transform(combined)

plt.scatter(reduced[:5000, 0], reduced[:5000, 1], alpha=0.5, label="Real")
plt.scatter(reduced[5000:, 0], reduced[5000:, 1], alpha=0.5, label="Fake")
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/pca.png")
plt.clf()


# =========================
# 📉 TSNE CHECK
# =========================
tsne = TSNE(n_components=2, perplexity=30)
reduced = tsne.fit_transform(combined.sample(2000))

plt.scatter(reduced[:1000, 0], reduced[:1000, 1], alpha=0.5, label="Real")
plt.scatter(reduced[1000:, 0], reduced[1000:, 1], alpha=0.5, label="Fake")
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/tsne.png")
plt.clf()


print("\n✅ Improved GAN completed")