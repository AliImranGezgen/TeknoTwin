#Farklı datasetleri FTRye uygun etkiketleyip tek dataset altında birleştirmek için

import shutil
from collections import defaultdict
from pathlib import Path

import yaml


PROJECT_ROOT = Path(r"C:\Users\msi\Desktop\TeknoTwin")

EXTERNAL_DIR = PROJECT_ROOT / "datasets" / "external"
OUTPUT_DATASET = PROJECT_ROOT / "datasets" / "vantisd_driver_ready"



OUTPUT_NAMES = [
    "sigara_icme",
    "telefonla_konusma",
    "su_icme",
    "esneme",
    "arkaya_bakma",
    "etrafa_bakinma",
    "emniyet_kemeri_ihlali",
]


# Hazir datasetlerdeki sinif adlarini bizim FTR etiketlerine cevirir.
# Sadece guvenli eslesmeleri kullaniyoruz.
CLASS_NAME_MAPPING = {
    # -------------------------
    # sigara_icme
    # -------------------------
    "smoking": "sigara_icme",
    "smoke": "sigara_icme",
    "cigarette": "sigara_icme",

    # -------------------------
    # telefonla_konusma
    # -------------------------
    "phone": "telefonla_konusma",
    "phone usage": "telefonla_konusma",
    "cellphone": "telefonla_konusma",
    "cell phone": "telefonla_konusma",
    "mobile": "telefonla_konusma",
    "mobiles": "telefonla_konusma",
    "mobile phone": "telefonla_konusma",

    "c2 taking on the phone right": "telefonla_konusma",
    "c2 talking on the phone right": "telefonla_konusma",
    "c4 talking on the phone left": "telefonla_konusma",
    "c2 talking on the phone": "telefonla_konusma",
    "talking on the phone": "telefonla_konusma",
    "talking on the phone left": "telefonla_konusma",
    "talking on the phone right": "telefonla_konusma",

    # -------------------------
    # su_icme
    # -------------------------
    "drinking": "su_icme",
    "drink": "su_icme",
    "c6 drinking": "su_icme",
    "c4 drinking": "su_icme",

    # -------------------------
    # esneme
    # -------------------------
    "yawning": "esneme",
    "yawn": "esneme",
    "d1 yawning": "esneme",

    # -------------------------
    # arkaya_bakma
    # -------------------------
    "reaching behind": "arkaya_bakma",
    "reach behind": "arkaya_bakma",
    "c7 reaching behind": "arkaya_bakma",
    "c5 reaching behind": "arkaya_bakma",
    "looking back": "arkaya_bakma",
    "look back": "arkaya_bakma",

    # -------------------------
    # etrafa_bakinma
    # -------------------------
    "talking to passenger": "etrafa_bakinma",
    "talking to passanger": "etrafa_bakinma",
    "c9 talking to passenger": "etrafa_bakinma",
    "c9 talking to passanger": "etrafa_bakinma",
    "c7 talking to passenger": "etrafa_bakinma",
    "looking away": "etrafa_bakinma",
    "look away": "etrafa_bakinma",

    # -------------------------
    # emniyet_kemeri_ihlali
    # -------------------------
    # Dikkat:
    # "seatbelt" tek basina kemer var anlamina gelebilir.
    # Bu yuzden sadece acikca "no seatbelt" anlamina gelen siniflari ceviriyoruz.
    "no seatbelt": "emniyet_kemeri_ihlali",
    "noseatbelt": "emniyet_kemeri_ihlali",
    "without seatbelt": "emniyet_kemeri_ihlali",
    "seatbelt violation": "emniyet_kemeri_ihlali",
    "unfastened seatbelt": "emniyet_kemeri_ihlali",
    "not wearing seatbelt": "emniyet_kemeri_ihlali",
}


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# False:
#   Sadece bizim siniflara ait kutusu olan goruntuleri alir.
#
# True:
#   Eslesen kutu olmayan goruntuleri de bos label ile negatif ornek olarak alir.
#
# Simdilik False kalsin. Dataseti temiz tutar.
COPY_IMAGES_WITH_NO_MAPPED_BOXES = False


def normalize_class_name(name: str) -> str:
    """
    Dataset sinif isimlerini standart hale getirir.

    Ornek:
    "Phone_Usage" -> "phone usage"
    "c4-talking-on-the-phone-left" -> "c4 talking on the phone left"
    "no-seatbelt" -> "no seatbelt"
    """
    text = str(name).strip().lower()

    text = text.replace("_", " ")
    text = text.replace("-", " ")

    while "  " in text:
        text = text.replace("  ", " ")

    return text


def safe_name(text: str) -> str:
    """
    Dosya prefixlerinde kullanmak icin dataset adini temizler.
    """
    text = str(text).strip().lower()

    replacements = {
        " ": "_",
        "-": "_",
        ".": "_",
        "(": "",
        ")": "",
        "[": "",
        "]": "",
        "{": "",
        "}": "",
        ",": "",
        ";": "",
        "'": "",
        '"': "",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    while "__" in text:
        text = text.replace("__", "_")

    return text


def load_yaml(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_names(names):
    """
    Roboflow bazen:

    names:
      0: phone
      1: smoking

    bazen:

    names: ["phone", "smoking"]

    formatinda verir. Ikisini de listeye ceviriyoruz.
    """
    if isinstance(names, dict):
        return [names[key] for key in sorted(names.keys(), key=lambda x: int(x))]

    if isinstance(names, list):
        return names

    return []


def prepare_output_dirs():
    """
    Eski birlesik dataset varsa siler ve sifirdan olusturur.
    """
    if OUTPUT_DATASET.exists():
        shutil.rmtree(OUTPUT_DATASET)

    for split in ["train", "val", "test"]:
        (OUTPUT_DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)


def find_split_dirs(dataset_root: Path, target_split: str):
    """
    Datasetlerde genelde iki tip yapi var:

    train/images
    train/labels
    valid/images
    valid/labels
    test/images
    test/labels

    veya:

    train/images
    train/labels
    val/images
    val/labels
    test/images
    test/labels
    """
    if target_split == "train":
        candidates = ["train"]
    elif target_split == "val":
        candidates = ["val", "valid"]
    elif target_split == "test":
        candidates = ["test"]
    else:
        candidates = [target_split]

    for candidate in candidates:
        images_dir = dataset_root / candidate / "images"
        labels_dir = dataset_root / candidate / "labels"

        if images_dir.exists() and labels_dir.exists():
            return images_dir, labels_dir

    return None, None


def build_class_id_mapping(source_names):
    """
    Eski class id -> yeni class id donusumunu kurar.

    Ornek kaynak:
      0: Drinking
      2: Phone_Usage
      4: Yawning
      5: smoking

    Ornek cikti:
      0 -> 2  # su_icme
      2 -> 1  # telefonla_konusma
      4 -> 3  # esneme
      5 -> 0  # sigara_icme
    """
    output_name_to_id = {name: idx for idx, name in enumerate(OUTPUT_NAMES)}
    mapping = {}

    for old_id, source_name in enumerate(source_names):
        normalized = normalize_class_name(source_name)
        target_name = CLASS_NAME_MAPPING.get(normalized)

        if target_name is None:
            continue

        if target_name not in output_name_to_id:
            continue

        new_id = output_name_to_id[target_name]
        mapping[old_id] = new_id

    return mapping


def convert_label_file(source_label_path: Path, class_id_mapping):
    """
    YOLO label satir formati:

    class_id x_center y_center width height

    Biz burada sadece class_id degerini degistiriyoruz.
    Kutu koordinatlari aynen korunuyor.
    """
    converted_lines = []
    class_counts = defaultdict(int)

    if not source_label_path.exists():
        return converted_lines, class_counts

    with open(source_label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 5:
            continue

        try:
            old_class_id = int(float(parts[0]))
        except ValueError:
            continue

        if old_class_id not in class_id_mapping:
            continue

        new_class_id = class_id_mapping[old_class_id]

        # YOLO detection icin sadece ilk 4 koordinati aliyoruz.
        # Eger segmentation/keypoint gibi ek degerler varsa bu modelde kullanmiyoruz.
        coords = parts[1:5]

        new_line = " ".join([str(new_class_id)] + coords)

        converted_lines.append(new_line)
        class_counts[new_class_id] += 1

    return converted_lines, class_counts


def process_dataset(yaml_path: Path, global_counts):
    dataset_root = yaml_path.parent
    data = load_yaml(yaml_path)
    source_names = normalize_names(data.get("names", []))

    class_id_mapping = build_class_id_mapping(source_names)

    print()
    print("====================================")
    print(f"DATASET: {dataset_root.name}")
    print("Kaynak siniflar:")

    for idx, name in enumerate(source_names):
        normalized = normalize_class_name(name)

        if idx in class_id_mapping:
            new_id = class_id_mapping[idx]
            print(f"  [MAP]  {idx}: {name} ({normalized}) -> {new_id}: {OUTPUT_NAMES[new_id]}")
        else:
            print(f"  [SKIP] {idx}: {name} ({normalized})")

    if not class_id_mapping:
        print("Bu dataset icinde kullanilacak sinif yok. Atlandi.")
        return

    dataset_prefix = safe_name(dataset_root.name)

    for split in ["train", "val", "test"]:
        source_images_dir, source_labels_dir = find_split_dirs(dataset_root, split)

        if source_images_dir is None or source_labels_dir is None:
            print(f"[{split}] split bulunamadi. Atlandi.")
            continue

        target_images_dir = OUTPUT_DATASET / "images" / split
        target_labels_dir = OUTPUT_DATASET / "labels" / split

        image_files = [
            p for p in source_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        copied_images = 0
        copied_boxes = 0

        for image_path in image_files:
            source_label_path = source_labels_dir / f"{image_path.stem}.txt"

            converted_lines, class_counts = convert_label_file(
                source_label_path=source_label_path,
                class_id_mapping=class_id_mapping,
            )

            if not converted_lines and not COPY_IMAGES_WITH_NO_MAPPED_BOXES:
                continue

            new_image_name = f"{dataset_prefix}_{image_path.name}"
            new_label_name = f"{Path(new_image_name).stem}.txt"

            target_image_path = target_images_dir / new_image_name
            target_label_path = target_labels_dir / new_label_name

            shutil.copy2(image_path, target_image_path)

            with open(target_label_path, "w", encoding="utf-8") as f:
                if converted_lines:
                    f.write("\n".join(converted_lines) + "\n")
                else:
                    f.write("")

            copied_images += 1
            copied_boxes += len(converted_lines)

            for class_id, count in class_counts.items():
                global_counts[class_id] += count

        print(f"[{split}] goruntu={copied_images}, kutu={copied_boxes}")


def write_data_yaml():
    """
    YOLOv8 egitimi icin final data.yaml dosyasini olusturur.
    """
    data = {
        "path": str(OUTPUT_DATASET).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(OUTPUT_NAMES)},
    }

    with open(OUTPUT_DATASET / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=False, sort_keys=False)


def print_dataset_file_counts():
    print()
    print("Dosya sayilari:")

    for split in ["train", "val", "test"]:
        image_dir = OUTPUT_DATASET / "images" / split
        label_dir = OUTPUT_DATASET / "labels" / split

        image_count = len([p for p in image_dir.iterdir() if p.is_file()])
        label_count = len([p for p in label_dir.iterdir() if p.is_file()])

        print(f"  {split}: images={image_count}, labels={label_count}")


def main():
    yaml_files = sorted(
        list(EXTERNAL_DIR.rglob("data.yaml")) + list(EXTERNAL_DIR.rglob("data.yml"))
    )

    if not yaml_files:
        print(f"Dataset data.yaml bulunamadi: {EXTERNAL_DIR}")
        return

    prepare_output_dirs()

    global_counts = defaultdict(int)

    print("Toplu YOLO dataset donusturme basladi.")
    print(f"Kaynak klasor: {EXTERNAL_DIR}")
    print(f"Cikti klasoru: {OUTPUT_DATASET}")
    print(f"Bulunan data.yaml sayisi: {len(yaml_files)}")

    for yaml_path in yaml_files:
        process_dataset(yaml_path, global_counts)

    write_data_yaml()
    print_dataset_file_counts()

    print()
    print("====================================")
    print("DONUSTURME TAMAMLANDI")
    print("====================================")
    print(f"Cikti dataset: {OUTPUT_DATASET}")
    print(f"Yeni data.yaml: {OUTPUT_DATASET / 'data.yaml'}")
    print()
    print("Final sinif kutu sayilari:")

    for class_id, class_name in enumerate(OUTPUT_NAMES):
        print(f"  {class_id}: {class_name} -> {global_counts[class_id]} kutu")


if __name__ == "__main__":
    main()