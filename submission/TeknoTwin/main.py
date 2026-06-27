import json
import os
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.predict import run_inference


def main():
    input_path = "/app/data/input/video.mp4"
    output_path = "/app/data/output/results.json"
    weights_path = "/app/weights/best_model.pt"

    if not os.path.exists(input_path):
        print(f"Hata: Girdi videosu bulunamadi -> {input_path}")
        sys.exit(1)

    print("TeknoTwin VANTIS-Drive inference baslatildi.")
    print(f"Girdi videosu: {input_path}")
    print(f"Model agirligi: {weights_path}")

    try:
        output_data = run_inference(
            video_path=input_path,
            weights_path=weights_path
        )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"Islem tamamlandi. Cikti kaydedildi: {output_path}")

    except Exception as e:
        print(f"Inference sirasinda hata olustu: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()