import os
import pandas as pd

SEP  = "=" * 52
DASH = "-" * 40

def get_label(df):
    for col in df.columns:
        if col.lower() in ["label", "class", "attack", "target"]:
            return col
    return None


def _load_folder(folder_path, folder_name, file_offset, nrows):
    """Load and align all CSVs within a single folder. Returns aligned DataFrame or None."""
    dfs   = []
    count = file_offset

    csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]
    if not csv_files:
        return None, file_offset

    print(f"\n📁 {folder_name}  ({len(csv_files)} files)")

    for f in csv_files:
        count += 1
        path  = os.path.join(folder_path, f)
        print(f"  [{count:>3}] 📄 {f}", end=" ... ", flush=True)
        try:
            df = pd.read_csv(path, low_memory=False, nrows=nrows)
            label_col = get_label(df)
            if not label_col:
                print("⚠  skipped (no label)")
                continue
            df["target"] = df[label_col]
            dfs.append(df)
            print(f"✔  {df.shape}  label='{label_col}'")
        except Exception as e:
            print(f"❌ {e}")

    if not dfs:
        return None, count

    # align within folder — same capture tool = same schema, intersection is safe
    common = set(dfs[0].columns)
    for df in dfs[1:]:
        common &= set(df.columns)

    if len(common) < 5:
        # fallback to union if even within-folder schemas diverge
        all_cols = set()
        for df in dfs:
            all_cols |= set(df.columns)
        common = all_cols
        dfs = [df.reindex(columns=list(common), fill_value=0) for df in dfs]
        print(f"  ⚠  union fallback: {len(common)} columns")
    else:
        print(f"  ✔  common columns: {len(common)}")

    folder_df = pd.concat([d[list(common)] for d in dfs], ignore_index=True)
    print(f"  📦 folder shape: {folder_df.shape[0]:,} rows × {folder_df.shape[1]} cols")
    return folder_df, count


def load_and_align(dataset_path, nrows=None):
    """
    Loads CSVs folder-by-folder (attack/, dos/, normal/, etc.).
    Each folder is aligned independently — avoids cross-schema column collapse.
    Folders are then union-aligned and concatenated into one DataFrame.

    nrows : int or None — rows per file, None = full load
    """
    print(f"\n{SEP}\n📂 DATA LOADING STARTED\n{SEP}")
    if nrows:
        print(f"⚠  Sampling mode: {nrows:,} rows per file")

    # collect immediate subfolders + root-level CSVs
    entries = []
    for name in sorted(os.listdir(dataset_path)):
        full = os.path.join(dataset_path, name)
        if os.path.isdir(full):
            entries.append((full, name))
    # also handle CSVs sitting directly in dataset_path
    root_csvs = [f for f in os.listdir(dataset_path) if f.endswith(".csv")]
    if root_csvs:
        entries.insert(0, (dataset_path, "."))

    folder_dfs = []
    file_count = 0

    for folder_path, folder_name in entries:
        df_folder, file_count = _load_folder(folder_path, folder_name, file_count, nrows)
        if df_folder is not None:
            folder_dfs.append(df_folder)

    print(f"\n{SEP}\n📊 LOADING SUMMARY\n{SEP}")
    print(f"  Folders processed : {len(entries)}")
    print(f"  Folders with data : {len(folder_dfs)}")
    print(f"  Total files read  : {file_count}")

    if not folder_dfs:
        raise ValueError("❌ No valid CSV files loaded — check dataset path and label columns")

    # cross-folder union alignment — different folders may have different schemas
    print(f"\n🔗 Cross-folder alignment ({len(folder_dfs)} folder datasets)...")
    all_cols = set()
    for df in folder_dfs:
        all_cols |= set(df.columns)
    folder_dfs = [df.reindex(columns=list(all_cols), fill_value=0) for df in folder_dfs]
    print(f"  ✔ Union columns after cross-folder merge: {len(all_cols)}")

    print(f"\n📦 Concatenating all folders — this may take a moment...")
    final_df = pd.concat(folder_dfs, ignore_index=True)

    # duplicate fingerprint removal
    before = final_df.shape[0]
    final_df["__hash__"] = pd.util.hash_pandas_object(final_df.astype(str), index=False)
    final_df = final_df.drop_duplicates("__hash__").drop(columns="__hash__")
    removed  = before - final_df.shape[0]
    print(f"  Rows before dedup : {before:,}")
    print(f"  Rows after  dedup : {final_df.shape[0]:,}  (removed {removed:,} duplicates)")

    print(f"\n✅ DATA LOADING COMPLETE")
    print(f"  Final shape : {final_df.shape[0]:,} rows × {final_df.shape[1]} columns")

    return final_df
