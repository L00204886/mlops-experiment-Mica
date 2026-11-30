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

COPY requirements/serving.txt ./requirements/serving.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements/serving.txt

COPY VERSION ./VERSION
COPY src/__init__.py ./src/__init__.py
COPY src/common/ ./src/common/
COPY src/inference/ ./src/inference/
COPY src/monitoring/metrics.py ./src/monitoring/metrics.py
COPY src/monitoring/retrain_ops.py ./src/monitoring/retrain_ops.py
COPY src/monitoring/simulator.py ./src/monitoring/simulator.py
COPY src/monitoring/__init__.py ./src/monitoring/__init__.py
COPY src/monitoring/templates/ ./src/monitoring/templates/

COPY artifacts/model.onnx ./artifacts/model.onnx
COPY artifacts/reference_data.csv ./artifacts/reference_data.csv
COPY artifacts/model_metadata.json ./artifacts/model_metadata.json

RUN mkdir -p /app/data

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", "src.inference.app:app"]
