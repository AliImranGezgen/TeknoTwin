import os
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.utils import (
    default_vehicle_info,
    get_video_id,
    make_detection_event,
)


# İlk özel modelimizde kullanacağımız sınıflar.
# Eğitimden sonra best_model.pt içindeki sınıf isimleriyle aynı olmalı.
CLASS_NAME_MAP = {
    0: "sigara_icme",
    1: "telefonla_konusma",
    2: "slalom",
}


def run_yolo_on_video(video_path, weights_path, sample_fps=5, conf_threshold=0.25):
    detections = []

    if not os.path.exists(weights_path):
        print(f"Model agirligi bulunamadi: {weights_path}")
        return detections

    model = YOLO(weights_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)

    if original_fps <= 0:
        original_fps = 30.0

    frame_interval = max(int(original_fps / sample_fps), 1)

    frame_index = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_index % frame_interval != 0:
            frame_index += 1
            continue

        time_second = frame_index / original_fps

        results = model.predict(
            source=frame,
            conf=conf_threshold,
            verbose=False,
            device=0
        )

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                label = CLASS_NAME_MAP.get(class_id)

                if label is None:
                    continue

                event = make_detection_event(
                    time_second=time_second,
                    label=label,
                    confidence=confidence
                )

                if event is not None:
                    detections.append(event)

        frame_index += 1

    cap.release()

    return detections


def merge_repeated_events(events, min_time_gap=1.0):
    """
    Aynı etiketin ardışık framelerde defalarca yazılmasını azaltır.
    Örn: 3.1, 3.2, 3.3 saniyede telefonla_konusma geldiyse tek kayıt bırakır.
    """
    merged = []
    last_seen = {}

    for event in sorted(events, key=lambda x: x["zaman_saniye"]):
        label = event["etiket"]
        current_time = event["zaman_saniye"]

        if label not in last_seen:
            merged.append(event)
            last_seen[label] = current_time
            continue

        if current_time - last_seen[label] >= min_time_gap:
            merged.append(event)
            last_seen[label] = current_time

    return merged


def run_inference(video_path, weights_path):
    video_id = get_video_id(video_path)

    tespitler = run_yolo_on_video(
        video_path=video_path,
        weights_path=weights_path,
        sample_fps=5,
        conf_threshold=0.25
    )

    tespitler = merge_repeated_events(tespitler, min_time_gap=1.0)

    output = {
        "video_id": video_id,
        "arac_bilgisi": default_vehicle_info(),
        "tespitler": tespitler,
    }

    return output