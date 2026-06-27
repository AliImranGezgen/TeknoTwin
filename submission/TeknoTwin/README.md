# TeknoTwin - VANTIS-Drive

Bu proje, 5G ve yapay zeka destekli akilli yol guvenligi senaryosu icin gelistirilen video tabanli analiz sistemidir.

## Calisma Mantigi

Sistem, `/app/data/input/video.mp4` yolundaki giris videosunu okur, YOLO tabanli model ile surucu davranisi ve yol guvenligi tespitleri yapar ve sonucu `/app/data/output/results.json` dosyasina yazar.

## Cikti Formati

Cikti dosyasi asagidaki ana alanlari icerir:

- `video_id`
- `arac_bilgisi`
- `tespitler`

## Desteklenen Ilk Siniflar

- `sigara_icme`
- `telefonla_konusma`
- `slalom`

## Model Dosyasi

Model agirligi:

```text
/app/weights/best_model.pt
```

docker build -t teknofest/teknotwin:latest .

docker run --rm --gpus all \
  -v /path/to/video.mp4:/app/data/input/video.mp4 \
  -v /path/to/output:/app/data/output \
  teknofest/teknotwin:latest
