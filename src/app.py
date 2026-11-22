"""Stage 3 Serving Runtime: Donegal Mica Risk Prediction Service (`src/app.py`).

Pipeline Role:
- Lightweight, deterministic inference microservice backed by **ONNX Runtime**
  (`artifacts/model.onnx`) baked directly into the immutable container image
  (`l00204886/donegal-mica-api:v1.2.<N>-g<SHA>`).
- Avoids runtime pickle/scikit-learn deserialization and cold-start network fetches.

Core Endpoints:
- `GET /`:            Interactive Donegal Mica Structural Risk Assessment Web UI
- `POST /predict`:    Validates 6 physical input features, runs sub-millisecond ONNX
                      inference, appends to `data/inference_logs.csv`, and updates metrics
- `GET /health`:      Lightweight Kubernetes `livenessProbe`
- `GET /health/deep`: Canary `readinessProbe` running a live 2004 Buncrana high-risk
                      inference + 3-way ONNX SHA-256 provenance check
- `GET /metrics`:     Prometheus scrape target exposing latency, tier, and drift gauges
- `GET /monitor`:     Observability, Drift Simulator & Retraining UI (see `monitor_ops.py`)
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time
from typing import Any

from flask import Flask, Response, jsonify, render_template, request
import numpy as np
import onnxruntime as ort
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.domain import CANARY_PAYLOAD, FEATURE_BOUNDS, FEATURE_ORDER, classify_risk_tier
from src.monitor_ops import (
    CONTRACT_VIOLATIONS_TOTAL,
    FEATURE_GAUGES,
    HEALTH_CHECK_FAILURES_TOTAL,
    LAST_PREDICTED_SCORE,
    PREDICTION_LATENCY_SECONDS,
    PREDICTIONS_TOTAL,
    register_monitor_routes,
)


# ==============================================================================
# 1. Default Container Artifact & Log Paths
# ==============================================================================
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


# ==============================================================================
# 2. Flask Application Factory
# ==============================================================================
def create_app(
    model_path: Path | None = None,
    inference_log_path: Path | None = None,
    reference_data_path: Path | None = None,
    drift_report_path: Path | None = None,
) -> Flask:
    """Create and configure the Flask + ONNX Runtime inference application."""
    app = Flask(__name__, template_folder="templates")
    app.config["MODEL_ONNX_PATH"] = Path(model_path or DEFAULT_MODEL_PATH)
    app.config["INFERENCE_LOG_PATH"] = Path(inference_log_path or DEFAULT_INFERENCE_LOG_PATH)
    app.config["REFERENCE_DATA_PATH"] = Path(reference_data_path or DEFAULT_REFERENCE_PATH)
    app.config["DRIFT_REPORT_PATH"] = Path(drift_report_path or DEFAULT_DRIFT_REPORT_PATH)
    app.config["ORT_SESSION"] = None
    app.config["ORT_INPUT_NAME"] = None

    # --------------------------------------------------------------------------
    # Internal Helpers: Lazy ONNX Session Management & CSV Prediction Logging
    # --------------------------------------------------------------------------
    def _get_or_load_session() -> tuple[ort.InferenceSession | None, str | None, str | None]:
        """Return cached ONNX `InferenceSession`, initializing it once on first use."""
        onnx_file: Path = app.config["MODEL_ONNX_PATH"]
        if not onnx_file.exists():
            return None, None, f"Model file not found at {onnx_file}"

        session = app.config.get("ORT_SESSION")
        input_name = app.config.get("ORT_INPUT_NAME")
        if session is None:
            try:
                session = ort.InferenceSession(
                    str(onnx_file), providers=["CPUExecutionProvider"]
                )
                input_name = session.get_inputs()[0].name
                app.config["ORT_SESSION"] = session
                app.config["ORT_INPUT_NAME"] = input_name
            except Exception as exc:
                return None, None, f"Failed to initialize ONNX session: {exc}"
        return session, input_name, None

    # Pre-warm ONNX session at worker boot to eliminate first-request cold start
    _get_or_load_session()

    def _run_onnx_inference(feature_dict: dict[str, float]) -> float:
        """Pack validated features in canonical `FEATURE_ORDER` and run ONNX inference."""
        session, input_name, err = _get_or_load_session()
        if session is None or input_name is None:
            raise RuntimeError(err or "ONNX session unavailable")

        row = np.array(
            [[float(feature_dict[col]) for col in FEATURE_ORDER]], dtype=np.float32
        )
        raw_out = session.run(None, {input_name: row})[0]
        raw_score = float(np.asarray(raw_out).reshape(-1)[0])
        if not math.isfinite(raw_score):
            raise ValueError(f"Non-finite prediction returned by ONNX model: {raw_score}")
        return float(np.clip(raw_score, 0.0, 10.0))

    def _append_inference_log(
        features: dict[str, float],
        score: float,
        risk_tier: str,
        remediation_priority: bool,
    ) -> None:
        """Persist prediction record to CSV for downstream Evidently / KS drift monitoring."""
        log_file: Path = app.config["INFERENCE_LOG_PATH"]
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_exists = log_file.exists() and log_file.stat().st_size > 0
        fieldnames = (
            ["timestamp_utc"]
            + FEATURE_ORDER
            + ["mica_risk_score", "risk_tier", "remediation_priority"]
        )
        row_data: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **{col: features[col] for col in FEATURE_ORDER},
            "mica_risk_score": round(score, 2),
            "risk_tier": risk_tier,
            "remediation_priority": remediation_priority,
        }
        with log_file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_data)

    # --------------------------------------------------------------------------
    # UI & Kubernetes Health Probe Endpoints (`/`, `/health`, `/health/deep`)
    # --------------------------------------------------------------------------
    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/health")
    def health() -> tuple[Response, int]:
        """Fast Kubernetes `livenessProbe` confirming Gunicorn worker responsiveness."""
        return jsonify({"status": "ok"}), 200

    @app.get("/health/deep")
    def health_deep() -> tuple[Response, int]:
        """Deep Kubernetes `readinessProbe` executing a real canary ONNX inference."""
        start_ns = time.perf_counter_ns()
        onnx_file: Path = app.config["MODEL_ONNX_PATH"]
        try:
            session, input_name, err = _get_or_load_session()
            if session is None or input_name is None:
                raise RuntimeError(err or "ONNX session not initialized")

            row = np.array(
                [[float(CANARY_PAYLOAD[col]) for col in FEATURE_ORDER]], dtype=np.float32
            )
            raw_out = session.run(None, {input_name: row})[0]
            canary_score = float(np.asarray(raw_out).reshape(-1)[0])
            if not math.isfinite(canary_score) or not (0.0 <= canary_score <= 10.0):
                raise ValueError(
                    f"Canary score {canary_score} outside valid finite range [0.0, 10.0]"
                )

            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            tier, priority = classify_risk_tier(canary_score)
            provenance = get_model_provenance()

            return (
                jsonify(
                    {
                        "status": "healthy",
                        "app_version": provenance["release_tag"],
                        "environment": provenance["environment"],
                        "model_path": str(onnx_file),
                        "session_initialized": True,
                        "canary_input": CANARY_PAYLOAD,
                        "canary_score": round(canary_score, 2),
                        "canary_risk_tier": tier,
                        "canary_remediation_priority": priority,
                        "canary_latency_ms": latency_ms,
                        "model_provenance": provenance,
                    }
                ),
                200,
            )
        except Exception as exc:
            HEALTH_CHECK_FAILURES_TOTAL.inc()
            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            return (
                jsonify(
                    {
                        "status": "unhealthy",
                        "model_path": str(onnx_file),
                        "session_initialized": False,
                        "error": str(exc),
                        "canary_latency_ms": latency_ms,
                    }
                ),
                503,
            )

    # Wire up `/monitor` observability, KS drift, MLflow & GitOps routes
    get_model_provenance, compute_drift = register_monitor_routes(
        app=app,
        run_onnx_inference_fn=_run_onnx_inference,
        append_inference_log_fn=_append_inference_log,
        health_deep_fn=health_deep,
    )

    # --------------------------------------------------------------------------
    # Real-Time Prediction & Prometheus Scrape Endpoints (`/predict`, `/metrics`)
    # --------------------------------------------------------------------------
    @app.post("/predict")
    def predict() -> tuple[Response, int]:
        """Validate all 6 input features against physical bounds and return risk score."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a valid JSON object"}), 400

        validated_features: dict[str, float] = {}
        errors: list[str] = []

        # Enforce strict server-side input bounds matching Stage 1 Pandera schema
        for col, (low, high) in FEATURE_BOUNDS.items():
            if col not in payload:
                errors.append(f"Missing required feature '{col}'")
                continue
            try:
                val = float(payload[col])
                if not math.isfinite(val):
                    raise ValueError("not finite")
            except (TypeError, ValueError):
                errors.append(f"Feature '{col}' must be a valid number")
                continue

            if not (low <= val <= high):
                errors.append(
                    f"Feature '{col}' value {val} out of allowed bounds [{low}, {high}]"
                )
                continue
            validated_features[col] = val

        if errors:
            CONTRACT_VIOLATIONS_TOTAL.inc()
            app.config["CONTRACT_VIOLATION_COUNT"] = (
                int(app.config.get("CONTRACT_VIOLATION_COUNT", 0)) + 1
            )
            return jsonify({"error": "Validation failed", "details": errors}), 400

        start_time = time.perf_counter()
        try:
            score = _run_onnx_inference(validated_features)
        except Exception as exc:
            return jsonify({"error": f"Inference failure: {exc}"}), 503
        elapsed = time.perf_counter() - start_time

        risk_tier, remediation_priority = classify_risk_tier(score)
        PREDICTIONS_TOTAL.labels(risk_tier=risk_tier).inc()
        PREDICTION_LATENCY_SECONDS.observe(elapsed)
        LAST_PREDICTED_SCORE.set(score)
        for col, val in validated_features.items():
            FEATURE_GAUGES[col].set(val)

        _append_inference_log(validated_features, score, risk_tier, remediation_priority)
        return (
            jsonify(
                {
                    "mica_risk_score": round(score, 2),
                    "risk_tier": risk_tier,
                    "remediation_priority": remediation_priority,
                    "latency_ms": round(elapsed * 1000.0, 3),
                    "features": validated_features,
                }
            ),
            200,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        """Refresh drift gauges and expose Prometheus text-format telemetry."""
        compute_drift(False)
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    return app


# Gunicorn WSGI entrypoint (`gunicorn src.app:app`)
app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
