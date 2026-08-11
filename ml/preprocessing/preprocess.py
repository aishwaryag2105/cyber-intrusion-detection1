import numpy as np

def preprocess(df):
    # ── Strong validation ──────────────────────────────────────────────────────
    df = df.loc[:, ~df.columns.duplicated()]   # drop duplicate column names
    df = df.dropna(how="all")                  # drop fully null rows
    df = df[df["target"].notna()]              # drop rows with missing label

    # ── Clean numeric values ───────────────────────────────────────────────────
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(df.median(numeric_only=True))

    y = df["target"]
    X = df.drop(columns=["target"])
    X = X.select_dtypes(include=[np.number])

    if X.shape[1] == 0:
        raise ValueError("❌ No numeric features found after preprocessing")

    return X, y
