#Harici YOLO datasetlerin sınıflarını ve kutu sayılarını incelemek için

from collections import defaultdict
from pathlib import Path

import yaml


PROJECT_ROOT = Path(r"C:\Users\msi\Desktop\TeknoTwin")
EXTERNAL_DIR = PROJECT_ROOT / "datasets" / "external"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_names(names):
    if isinstance(names, dict):
        return [names[key] for key in sorted(names.keys(), key=lambda x: int(x))]

    if isinstance(names, list):
        return names

    return []


def find_split_dirs(dataset_root: Path, split: str):
    if split == "train":
        candidates = ["train"]
    elif split == "val":
        candidates = ["val", "valid"]
    elif split == "test":
        candidates = ["test"]
    else:
        candidates = [split]

    for candidate in candidates:
        images_dir = dataset_root / candidate / "images"
        labels_dir = dataset_root / candidate / "labels"

        if images_dir.exists() and labels_dir.exists():
            return images_dir, labels_dir

    return None, None


def count_images(images_dir: Path):
    if images_dir is None or not images_dir.exists():
        return 0

    return len([
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ])


def count_label_boxes(labels_dir: Path):
    class_counts = defaultdict(int)
    total_boxes = 0
    label_file_count = 0
    empty_label_file_count = 0

    if labels_dir is None or not labels_dir.exists():
        return class_counts, total_boxes, label_file_count, empty_label_file_count

    label_files = [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]

    for label_file in label_files:
        label_file_count += 1

        with open(label_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        if not lines:
            empty_label_file_count += 1
            continue

        for line in lines:
            parts = line.split()

            if len(parts) < 5:
                continue

            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue

            class_counts[class_id] += 1
            total_boxes += 1

    return class_counts, total_boxes, label_file_count, empty_label_file_count


def inspect_dataset(yaml_path: Path):
    dataset_root = yaml_path.parent

    try:
        data = load_yaml(yaml_path)
    except Exception as e:
        print(f"[HATA] YAML okunamadi: {yaml_path} -> {e}")
        return

    names = normalize_names(data.get("names", []))

    global_class_counts = defaultdict(int)
    global_image_count = 0
    global_box_count = 0
    global_label_file_count = 0
    global_empty_label_file_count = 0

    print()
    print("============================================================")
    print(f"DATASET: {dataset_root}")
    print(f"YAML: {yaml_path.name}")
    print("SINIFLAR:")

    for idx, name in enumerate(names):
        print(f"  {idx}: {name}")

    print()
    print("SPLIT SAYILARI:")

    for split in ["train", "val", "test"]:
        images_dir, labels_dir = find_split_dirs(dataset_root, split)

        if images_dir is None or labels_dir is None:
            print(f"  {split}: bulunamadi")
            continue

        image_count = count_images(images_dir)
        class_counts, total_boxes, label_file_count, empty_label_file_count = count_label_boxes(labels_dir)

        global_image_count += image_count
        global_box_count += total_boxes
        global_label_file_count += label_file_count
        global_empty_label_file_count += empty_label_file_count

        for class_id, count in class_counts.items():
            global_class_counts[class_id] += count

        print(
            f"  {split}: images={image_count}, "
            f"label_files={label_file_count}, "
            f"empty_labels={empty_label_file_count}, "
            f"boxes={total_boxes}"
        )

    print()
    print("KUTU SAYILARI / SINIF:")

    if not global_class_counts:
        print("  Bu dataset icin label kutusu bulunamadi.")
    else:
        for class_id in sorted(global_class_counts.keys()):
            class_name = names[class_id] if 0 <= class_id < len(names) else "UNKNOWN_CLASS_ID"
            print(f"  {class_id}: {class_name} -> {global_class_counts[class_id]} kutu")

    print()
    print("GENEL TOPLAM:")
    print(f"  images={global_image_count}")
    print(f"  label_files={global_label_file_count}")
    print(f"  empty_labels={global_empty_label_file_count}")
    print(f"  boxes={global_box_count}")


def main():
    yaml_files = sorted(
        list(EXTERNAL_DIR.rglob("data.yaml")) + list(EXTERNAL_DIR.rglob("data.yml"))
    )

    if not yaml_files:
        print(f"data.yaml bulunamadi: {EXTERNAL_DIR}")
        return

    print("====================================")
    print("External YOLO dataset inceleme raporu")
    print("====================================")
    print(f"External klasor: {EXTERNAL_DIR}")
    print(f"Bulunan dataset sayisi: {len(yaml_files)}")

    for yaml_path in yaml_files:
        inspect_dataset(yaml_path)


if __name__ == "__main__":
    main()