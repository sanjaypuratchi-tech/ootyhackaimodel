FROM python:3.11-slim

WORKDIR /app

# System libraries for OpenCV, soundfile/libsndfile, and audio decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

ENV BTC_HOST=0.0.0.0
ENV BTC_PORT=8000

EXPOSE 8000

CMD ["python", "run.py"]
