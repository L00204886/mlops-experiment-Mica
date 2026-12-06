# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""WSGI Application Factory (`src/inference/app.py`).

Purpose & Context:
    Composes the three single-responsibility Flask Blueprints (`ui`, `api`, `metrics`) into
    a unified Gunicorn WSGI application for both `testing` and `production` Kubernetes pods.

Why It Exists:
    Separates inference (`onnxruntime`), Web UI (`templates/index.html`), and monitoring
    (`prometheus_client` + MLflow registry provenance) while sharing one in-memory engine,
    provenance tracker, and initial baseline telemetry warm-up at startup.

Inputs, Outputs & Dependencies:
    - Inputs: `MODEL_ONNX_PATH`, `REFERENCE_DATA_PATH`, `INFERENCE_LOG_PATH`, `PORT` env vars
      or explicit factory arguments used by `tests/test_pipeline.py`.
    - Outputs: Configured Flask `app` (`src.inference.app:app`).
    - Dependencies: `flask`, `src.inference.api`, `src.inference.ui`, `src.monitoring.*`.
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask

from src.inference.api import InferenceEngine, create_api_blueprint
from src.inference.ui import create_ui_blueprint
from src.monitoring.metrics import create_metrics_blueprint, evaluate_live_drift_gauges
from src.monitoring.provenance import MLflowProvenanceTracker


DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_ONNX_PATH", "artifacts/model.onnx"))
DEFAULT_REFERENCE_PATH = Path(
    os.environ.get("REFERENCE_DATA_PATH", "artifacts/reference_data.csv")
)
DEFAULT_INFERENCE_LOG_PATH = Path(
    os.environ.get("INFERENCE_LOG_PATH", "data/inference_logs.csv")
)


def create_app(
    model_path: Path | None = None,
    inference_log_path: Path | None = None,
    reference_data_path: Path | None = None,
) -> Flask:
    """Instantiate and wire the Donegal Mica Flask application and background gauges.

    Note on Gunicorn Concurrency:
        Containers run `--workers 1 --threads 4` so in-memory Prometheus counters and the
        rolling CSV drift window stay unified per Kubernetes pod.

    Args:
        model_path: Override path to baked `model.onnx` (defaults to `MODEL_ONNX_PATH`).
        inference_log_path: Override path to append organic predictions (`INFERENCE_LOG_PATH`).
        reference_data_path: Override training baseline CSV (`REFERENCE_DATA_PATH`).

    Returns:
        Configured Flask application with UI, API, and `/metrics` Blueprints registered.
    """
    app = Flask(__name__)
    app.config["MODEL_ONNX_PATH"] = Path(model_path or DEFAULT_MODEL_PATH)
    app.config["INFERENCE_LOG_PATH"] = Path(
        inference_log_path or DEFAULT_INFERENCE_LOG_PATH
    )
    app.config["REFERENCE_DATA_PATH"] = Path(
        reference_data_path or DEFAULT_REFERENCE_PATH
    )

    # Initialize in-memory ONNX Runtime session and stdlib MLflow Registry provenance tracker
    engine = InferenceEngine(
        model_path=app.config["MODEL_ONNX_PATH"],
        inference_log_path=app.config["INFERENCE_LOG_PATH"],
    )
    provenance = MLflowProvenanceTracker(app, baked_meta=engine.baked_meta, onnx_sha256=engine.onnx_sha256)

    def refresh_drift() -> dict:
        return evaluate_live_drift_gauges(
            reference_path=app.config["REFERENCE_DATA_PATH"],
            inference_log_path=app.config["INFERENCE_LOG_PATH"],
        )

    # Pre-warm drift and provenance gauges once at WSGI startup so Prometheus's first
    # 2s scrape after pod rollout immediately receives populated baseline series.
    refresh_drift()
    provenance.get_model_provenance()

    api_bp = create_api_blueprint(
        app=app,
        engine=engine,
        provenance_fn=provenance.get_model_provenance,
    )

    app.register_blueprint(create_ui_blueprint())
    app.register_blueprint(api_bp)
    app.register_blueprint(
        create_metrics_blueprint(refresh_drift, provenance.get_model_provenance)
    )

    return app


# Gunicorn WSGI entrypoint (`gunicorn src.inference.app:app`)
app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
