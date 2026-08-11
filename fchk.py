import pandas as pd

for name in ["train", "valid", "test"]:
    df = pd.read_csv(f"dataset_split/{name}.csv")
    print(f"\n{name.upper()} distribution:")
    print(df["target"].value_counts())