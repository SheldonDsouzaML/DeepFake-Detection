# Portable CPU-first API runtime. ML dependencies are opt-in so local API
# development does not download PyTorch or model-serving packages.
FROM python:3.11-slim

ARG INSTALL_INFERENCE=false
ARG INSTALL_ONNX=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# OpenCV runtime dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY backend ./backend

RUN python -m pip install --upgrade pip \
    && pip install . \
    && if [ "$INSTALL_INFERENCE" = "true" ]; then pip install ".[inference]"; fi \
    && if [ "$INSTALL_ONNX" = "true" ]; then pip install ".[onnx]"; fi

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
