#Videolardan frame çıkarmak için

import csv
from pathlib import Path

import cv2


PROJECT_ROOT = Path(r"C:\Users\msi\Desktop\TeknoTwin")

RAW_TEST_VIDEO_DIR = PROJECT_ROOT / "datasets" / "vantisd_v1" / "raw_test_videos"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "vantisd_v1" / "test_labeling_pool"
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "vantisd_v1" / "test_frame_manifest.csv"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


TARGET_FPS = 3


MAX_FRAMES_PER_VIDEO = 180

CLEAN_OUTPUT_DIR = True


def clean_name(text: str) -> str:
    text = text.strip().lower()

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


def prepare_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if CLEAN_OUTPUT_DIR:
        for file in OUTPUT_DIR.glob("*"):
            if file.is_file():
                file.unlink()


def collect_videos():
    videos = []

    for file_path in RAW_TEST_VIDEO_DIR.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(file_path)

    return sorted(videos)


def extract_frames(video_path: Path, manifest_rows: list):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[SKIP] Video acilamadi: {video_path}")
        return 0

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if original_fps <= 0:
        original_fps = 30.0

    frame_interval = max(int(original_fps / TARGET_FPS), 1)

    source_name = clean_name(video_path.stem)

    frame_index = 0
    saved_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_index % frame_interval == 0:
            output_name = f"test_{source_name}_frame_{saved_count:06d}.jpg"
            output_path = OUTPUT_DIR / output_name

            cv2.imwrite(str(output_path), frame)

            time_second = frame_index / original_fps

            manifest_rows.append({
                "output_file": output_name,
                "source_file": str(video_path),
                "frame_index": frame_index,
                "time_second": round(time_second, 3),
            })

            saved_count += 1

            if saved_count >= MAX_FRAMES_PER_VIDEO:
                break

        frame_index += 1

    cap.release()

    duration = total_frames / original_fps if original_fps > 0 else 0

    print(
        f"[VIDEO] {video_path.name} | "
        f"FPS: {original_fps:.2f} | "
        f"Sure: {duration:.2f} sn | "
        f"Kaydedilen: {saved_count}"
    )

    return saved_count


def write_manifest(rows):
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "output_file",
            "source_file",
            "frame_index",
            "time_second",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not RAW_TEST_VIDEO_DIR.exists():
        print(f"Test video klasoru bulunamadi: {RAW_TEST_VIDEO_DIR}")
        return

    prepare_output_dir()

    videos = collect_videos()

    if not videos:
        print(f"Test videosu bulunamadi: {RAW_TEST_VIDEO_DIR}")
        return

    print("===================================")
    print("TeknoTwin test frame extractor")
    print("===================================")
    print(f"Kaynak klasor: {RAW_TEST_VIDEO_DIR}")
    print(f"Cikti klasoru: {OUTPUT_DIR}")
    print(f"Bulunan video sayisi: {len(videos)}")
    print("-----------------------------------")

    manifest_rows = []
    total_saved = 0

    for video_path in videos:
        total_saved += extract_frames(video_path, manifest_rows)

    write_manifest(manifest_rows)

    print("-----------------------------------")
    print("Islem tamamlandi.")
    print(f"Toplam kaydedilen frame: {total_saved}")
    print(f"Manifest: {MANIFEST_PATH}")
    print("===================================")


if __name__ == "__main__":
    main()