#YOLO model eğitimini Python üzerinden başlatma

from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data=r"datasets\vantisd_driver_ready\data.yaml",
        epochs=40,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        project=r"runs\detect",
        name="driver_ready_v1",
    )


if __name__ == "__main__":
    main()