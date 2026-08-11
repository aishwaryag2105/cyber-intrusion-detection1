import os
import shutil
import random

def split_dataset(input_dir, output_dir, seed=42):
    random.seed(seed)

    # Only 3 folders
    for split in ["train", "valid", "test"]:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    for class_name in os.listdir(input_dir):
        class_path = os.path.join(input_dir, class_name)

        if not os.path.isdir(class_path):
            continue

        files = [f for f in os.listdir(class_path) if f.endswith(".csv")]
        random.shuffle(files)

        n = len(files)

        train_size = int(0.7 * n)
        valid_size = int(0.15 * n)

        train_files = files[:train_size]
        valid_files = files[train_size:train_size + valid_size]
        test_files = files[train_size + valid_size:]

        split_map = {
            "train": train_files,
            "valid": valid_files,
            "test": test_files
        }

        for split, split_files in split_map.items():
            split_class_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(split_class_dir, exist_ok=True)

            for f in split_files:
                src = os.path.join(class_path, f)
                dst = os.path.join(split_class_dir, f)
                shutil.copy2(src, dst)

        print(f"{class_name}: Train={len(train_files)}, Valid={len(valid_files)}, Test={len(test_files)}")


# RUN
split_dataset("dataset", "dataset_split")