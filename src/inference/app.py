# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""WSGI Application Factory (`src/inference/app.py`).

Composes the four single-responsibility Flask Blueprints into one Gunicorn app:
1. `src.inference.ui`         -> Predictor Web UI (`GET /`)
2. `src.inference.api`        -> Pure REST ONNX Inference & Health API (`/predict`, `/health`, `/health/deep`)
3. `src.monitoring.metrics`   -> Prometheus Telemetry Exporter (`GET /metrics`)
4. `src.monitoring.simulator` -> Drift Simulator & Closed-Loop Retraining UI (`/monitor`, `/api/monitor/*`)
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask

from src.inference.api import InferenceEngine, create_api_blueprint
from src.inference.ui import create_ui_blueprint
from src.monitoring.metrics import create_metrics_blueprint
from src.monitoring.simulator import create_simulator_controller


DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_ONNX_PATH", "artifacts/model.onnx"))
DEFAULT_REFERENCE_PATH = Path(
    os.environ.get("REFERENCE_DATA_PATH", "artifacts/reference_data.csv")
)
DEFAULT_INFERENCE_LOG_PATH = Path(
    os.environ.get("INFERENCE_LOG_PATH", "data/inference_logs.csv")
)
DEFAULT_DRIFT_REPORT_PATH = Path(
    os.environ.get("DRIFT_REPORT_PATH", "artifacts/drift_report.html")
)


def create_app(
    model_path: Path | None = None,
    inference_log_path: Path | None = None,
    reference_data_path: Path | None = None,
    drift_report_path: Path | None = None,
) -> Flask:
    """Create and wire the Donegal Mica Flask application."""
    app = Flask(__name__)
    app.config["MODEL_ONNX_PATH"] = Path(model_path or DEFAULT_MODEL_PATH)
    app.config["INFERENCE_LOG_PATH"] = Path(
        inference_log_path or DEFAULT_INFERENCE_LOG_PATH
    )
    app.config["REFERENCE_DATA_PATH"] = Path(
        reference_data_path or DEFAULT_REFERENCE_PATH
    )
    app.config["DRIFT_REPORT_PATH"] = Path(
        drift_report_path or DEFAULT_DRIFT_REPORT_PATH
    )

    engine = InferenceEngine(
        model_path=app.config["MODEL_ONNX_PATH"],
        inference_log_path=app.config["INFERENCE_LOG_PATH"],
    )

    sim_bp, provenance_fn, refresh_drift_fn, bind_health_deep = (
        create_simulator_controller(
            app=app,
            predict_score_fn=engine.predict_score,
            append_log_fn=engine.append_log,
        )
    )
    api_bp, health_deep_fn = create_api_blueprint(
        app=app,
        engine=engine,
        provenance_fn=provenance_fn,
    )
    bind_health_deep(health_deep_fn)

    app.register_blueprint(create_ui_blueprint())
    app.register_blueprint(api_bp)
    app.register_blueprint(create_metrics_blueprint(refresh_drift_fn, provenance_fn))
    app.register_blueprint(sim_bp)

    return app


# Gunicorn WSGI entrypoint (`gunicorn src.inference.app:app`)
app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
