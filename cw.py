import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

# =========================
# 📥 LOAD DATA (IMPORTANT)
# =========================
# Change path if needed
df = pd.read_csv("dataset_split/train.csv")

# =========================
# 🎯 GET LABELS
# =========================
labels = df["target"]   # your label column

# =========================
# 🔤 ENCODE LABELS
# =========================
encoder = LabelEncoder()
y_train = encoder.fit_transform(labels)

# =========================
# 📊 COMPUTE CLASS COUNTS
# =========================
class_counts = np.bincount(y_train)

print("\n📊 Class counts:", class_counts)
print("Classes:", encoder.classes_)

# =========================
# ⚖ COMPUTE CLASS WEIGHTS
# =========================
class_weights = 1.0 / class_counts

# Normalize (recommended)
class_weights = class_weights / class_weights.sum() * len(class_counts)

# Convert to PyTorch tensor
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

print("\n⚖ Class weights:", class_weights_tensor)