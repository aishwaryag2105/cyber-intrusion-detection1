import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

def split_and_scale(X, y):
    if hasattr(X, "shape") and X.shape[1] == 0:
        raise ValueError("❌ Empty feature set passed to split_and_scale")
    if len(set(y)) < 2:
        raise ValueError("❌ Need at least 2 classes to split")
    if len(y) < 100:
        raise ValueError(f"❌ Dataset too small to split: {len(y)} samples")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    selector = VarianceThreshold(threshold=0.01)
    X_train  = selector.fit_transform(X_train)
    X_val    = selector.transform(X_val)
    X_test   = selector.transform(X_test)

    # ── Leakage validation ────────────────────────────────────────────────────
    train_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(X_train)))
    val_hashes   = set(pd.util.hash_pandas_object(pd.DataFrame(X_val)))
    test_hashes  = set(pd.util.hash_pandas_object(pd.DataFrame(X_test)))

    assert len(train_hashes & val_hashes)  == 0, "❌ Leakage detected: train/val overlap"
    assert len(train_hashes & test_hashes) == 0, "❌ Leakage detected: train/test overlap"

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler, selector
