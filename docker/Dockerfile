# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Model-Baked ONNX Runtime Serving Container (`docker/Dockerfile`)
# ==============================================================================
# Builds in ~5s using ONLY `requirements/serving.txt` and copies ONLY the
# runtime serving packages (`src/common`, `src/inference`, `src/monitoring`)
# plus pre-compiled ONNX model artifacts (`artifacts/`).

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_ONNX_PATH=/app/artifacts/model.onnx \
    REFERENCE_DATA_PATH=/app/artifacts/reference_data.csv \
    INFERENCE_LOG_PATH=/app/data/inference_logs.csv \
    PORT=5000

# 1. Install minimal 5-package runtime (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`)
#    in an isolated layer first so Docker Hub `:buildcache` reuses wheels across amd64/arm64 builds.
COPY requirements/serving.txt ./requirements/serving.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements/serving.txt

# 2. Copy ONLY runtime serving modules (`src/data` & `src/training` excluded to minimize image
#    size and ensure zero CI/GitHub credentials ever enter serving containers).
COPY VERSION ./VERSION
COPY src/__init__.py ./src/__init__.py
COPY src/common/ ./src/common/
COPY src/inference/ ./src/inference/
COPY src/monitoring/metrics.py ./src/monitoring/metrics.py
COPY src/monitoring/provenance.py ./src/monitoring/provenance.py
COPY src/monitoring/__init__.py ./src/monitoring/__init__.py

# 3. Model-Baked Container pattern: embed immutable `model.onnx`, training baseline `reference_data.csv`,
#    and SHA-256 `model_metadata.json` directly into the versioned image (`v1.2.<N>-g<sha7>`).
COPY artifacts/model.onnx ./artifacts/model.onnx
COPY artifacts/reference_data.csv ./artifacts/reference_data.csv
COPY artifacts/model_metadata.json ./artifacts/model_metadata.json

RUN mkdir -p /app/data

EXPOSE 5000

# 4. Run 1 Gunicorn worker with 4 threads per pod replica so in-memory Prometheus counters and
#    rolling `inference_logs.csv` drift windows remain unified within each Kubernetes pod.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", "src.inference.app:app"]
