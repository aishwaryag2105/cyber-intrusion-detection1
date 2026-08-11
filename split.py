import os
import shutil
import random

def split_dataset_folders(input_dir, output_dir, seed=42):
    random.seed(seed)

    splits = ["train", "valid", "test"]

    # Create base folders
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    # Process each class folder
    for class_name in os.listdir(input_dir):
        class_path = os.path.join(input_dir, class_name)

        if not os.path.isdir(class_path):
            continue

        print(f"\n📁 Processing class: {class_name}")

        files = [f for f in os.listdir(class_path) if f.endswith(".csv")]

        if len(files) == 0:
            print("⚠ No CSV files found, skipping")
            continue

        random.shuffle(files)
        n = len(files)

        # Compute split sizes
        train_size = int(0.7 * n)
        valid_size = int(0.15 * n)
        test_size = n - train_size - valid_size

        # Handle very small folders safely
        if n < 3:
            print("⚠ Too few files, assigning all to train")
            train_files = files
            valid_files = []
            test_files = []
        else:
            train_files = files[:train_size]
            valid_files = files[train_size:train_size + valid_size]
            test_files = files[train_size + valid_size:]

        split_map = {
            "train": train_files,
            "valid": valid_files,
            "test": test_files
        }

        # Copy files
        for split, split_files in split_map.items():
            split_class_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(split_class_dir, exist_ok=True)

            for file_name in split_files:
                src = os.path.join(class_path, file_name)
                dst = os.path.join(split_class_dir, file_name)

                shutil.copy2(src, dst)

        print(f"✔ Train: {len(train_files)}, Valid: {len(valid_files)}, Test: {len(test_files)}")


# ===== RUN =====
input_dir = "dataset"
output_dir = "dataset_split"

split_dataset_folders(input_dir, output_dir)