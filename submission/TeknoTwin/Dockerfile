FROM nvidia/cuda:12.1.0-base-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN mkdir -p /app/data/input /app/data/output /app/weights /app/src

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY weights/ /app/weights/
COPY src/ /app/src/
COPY main.py .
COPY README.md .

CMD ["python3", "main.py"]