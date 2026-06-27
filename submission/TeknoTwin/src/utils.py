import re
from pathlib import Path


VALID_ACTION_LABELS = {
    "arkaya_bakma",
    "esneme",
    "sigara_icme",
    "su_icme",
    "telefonla_konusma",
    "slalom",
    "etrafa_bakinma",
    "emniyet_kemeri_ihlali",
}

VALID_OBJECT_LABELS = {
    "teknocan",
    "bilgisayar",
}

VALID_PASSENGER_LABELS = {
    "arka_koltuk_1",
    "arka_koltuk_2",
    "on_koltuk",
}

VALID_VEHICLE_TYPES = {
    "sedan",
    "suv",
    "hatchback",
    "pickup",
    "minibus",
    "panelvan",
    "kamyon",
}

VALID_COLORS = {
    "beyaz",
    "siyah",
    "gri",
    "kirmizi",
    "mavi",
    "sari",
    "yesil",
    "turuncu",
    "kahverengi",
}


def normalize_plate(plate_text):
    if not plate_text:
        return ""

    plate = plate_text.upper()
    plate = re.sub(r"[^A-Z0-9]", "", plate)

    return plate


def is_valid_turkish_plate(plate):
    if not plate:
        return False

    pattern = r"^(0[1-9]|[1-7][0-9]|8[01])([A-Z]{1}\d{4,5}|[A-Z]{2}\d{3,4}|[A-Z]{3}\d{2,3})$"
    return re.match(pattern, plate) is not None


def get_category_from_label(label):
    if label in VALID_ACTION_LABELS:
        return "sofor_eylemi"

    if label in VALID_OBJECT_LABELS:
        return "nesneler"

    if label in VALID_PASSENGER_LABELS:
        return "yolcular"

    return None


def clamp_confidence(score):
    try:
        score = float(score)
    except Exception:
        return 0.0

    return max(0.0, min(1.0, score))


def make_detection_event(time_second, label, confidence):
    category = get_category_from_label(label)

    if category is None:
        return None

    return {
        "zaman_saniye": round(float(time_second), 2),
        "kategori": category,
        "etiket": label,
        "confidence_score": round(clamp_confidence(confidence), 4),
    }


def get_video_id(video_path):
    return Path(video_path).name


def default_vehicle_info():
    return {
        "tip": "suv",
        "plaka": "",
        "renk": "beyaz",
        "confidence_score": 0.0,
    }