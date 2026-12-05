FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    DEVICE=auto \
    PORT=8000

WORKDIR /app

# Install ffmpeg and libsndfile1 required for audio decoding across .wav/.mp3/.m4a/.flac
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app

# Install CPU PyTorch wheels by default (override TORCH_INDEX_URL for CUDA images)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch torchaudio && \
    pip install --no-cache-dir .

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/.cache/huggingface && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
