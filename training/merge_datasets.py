import os
import shutil
import yaml
from pathlib import Path

# ============================================================
# DATASET MERGER FOR SAFEVISION AI
# Combines construction + campus datasets into one
# unified dataset for YOLOv8 training
# ============================================================

# Define paths to each dataset
BASE_DIR = Path(__file__).parent.parent  # goes up to safevision-ai/
DATASETS = [
    BASE_DIR / "data" / "construction" / "hard-hat-workers",
    BASE_DIR / "data" / "construction" / "safety-vest",
    BASE_DIR / "data" / "campus" / "suspicious-activity",
]

# Output merged dataset path
OUTPUT_DIR = BASE_DIR / "data" / "merged"

# Master class list — combining all datasets into one
# We define this manually to avoid conflicts
MASTER_CLASSES = [
    "person",           # 0
    "helmet",           # 1
    "head",             # 2 (bare head = no helmet = violation)
    "with_vest",        # 3
    "no_vest",          # 4 (violation)
    "normal-action",    # 5
    "suspicious-suspect", # 6 (violation)
    "victim",           # 7 (violation)
    "weapon",           # 8 (violation)
]

# Map each dataset's original class IDs to master class IDs
# Format: "dataset_folder_name": {original_id: master_id}
CLASS_MAPPING = {
    "hard-hat-workers": {
        0: 2,  # head -> head (index 2)
        1: 1,  # helmet -> helmet (index 1)
        2: 0,  # person -> person (index 0)
    },
    "safety-vest": {
        0: 4,  # no_vest -> no_vest (index 4)
        1: 3,  # with_vest -> with_vest (index 3)
    },
    "suspicious-activity": {
        0: 5,  # normal-action -> normal-action (index 5)
        1: 6,  # suspicious-suspect -> suspicious-suspect (index 6)
        2: 7,  # victim -> victim (index 7)
        3: 8,  # weapon -> weapon (index 8)
    },
}


def remap_label_file(src_path, dst_path, mapping):
    """
    Reads a YOLO label file and remaps class IDs
    Each line in a YOLO label file looks like:
    class_id x_center y_center width height
    We only change the class_id, coordinates stay the same
    """
    with open(src_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 0:
            continue
        original_class = int(parts[0])
        # Remap to master class ID
        new_class = mapping.get(original_class, original_class)
        parts[0] = str(new_class)
        new_lines.append(" ".join(parts) + "\n")

    with open(dst_path, "w") as f:
        f.writelines(new_lines)


def merge_split(split_name):
    """
    Merges one split (train/valid/test) from all datasets
    into the output directory
    """
    print(f"\n📁 Merging {split_name} split...")

    out_images = OUTPUT_DIR / split_name / "images"
    out_labels = OUTPUT_DIR / split_name / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    total_files = 0

    for dataset_path in DATASETS:
        dataset_name = dataset_path.name
        mapping = CLASS_MAPPING.get(dataset_name, {})

        images_dir = dataset_path / split_name / "images"
        labels_dir = dataset_path / split_name / "labels"

        if not images_dir.exists():
            print(f"  ⚠️ Skipping {dataset_name} - no {split_name} split found")
            continue

        # Copy each image and its corresponding label
        for img_file in images_dir.iterdir():
            if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            # Add dataset name prefix to avoid filename conflicts
            new_name = f"{dataset_name}_{img_file.name}"

            # Copy image
            shutil.copy(img_file, out_images / new_name)

            # Remap and copy label
            label_file = labels_dir / (img_file.stem + ".txt")
            if label_file.exists():
                remap_label_file(
                    label_file,
                    out_labels / (Path(new_name).stem + ".txt"),
                    mapping
                )
            total_files += 1

    print(f"  ✅ {total_files} files merged into {split_name}")


def create_master_yaml():
    """
    Creates the master data.yaml file that tells
    YOLOv8 where data is and what classes exist
    """
    yaml_content = {
        "train": str(OUTPUT_DIR / "train" / "images"),
        "val": str(OUTPUT_DIR / "valid" / "images"),
        "test": str(OUTPUT_DIR / "test" / "images"),
        "nc": len(MASTER_CLASSES),
        "names": MASTER_CLASSES,
    }

    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print(f"\n✅ Master data.yaml created at {yaml_path}")
    print(f"   Total classes: {len(MASTER_CLASSES)}")
    print(f"   Classes: {MASTER_CLASSES}")


if __name__ == "__main__":
    print("🚀 SafeVision AI — Dataset Merger Starting...")
    print(f"   Output directory: {OUTPUT_DIR}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Merge all splits
    merge_split("train")
    merge_split("valid")
    merge_split("test")

    # Create master yaml
    create_master_yaml()

    print("\n🎉 Dataset merge complete! Ready for training.")