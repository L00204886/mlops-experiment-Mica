"""Donegal Mica Risk Prediction Service (Flask + ONNX Runtime + Prometheus).

Exposes:
- `GET /`: Interactive Donegal Mica Risk Dashboard UI
- `POST /predict`: Validates 6 input features, runs ONNX inference, logs prediction
  to `data/inference_logs.csv`, updates Prometheus metrics, and returns
  `mica_risk_score`, `risk_tier`, and `remediation_priority`.
- `GET /health`: Lightweight liveness endpoint.
- `GET /health/deep`: Canary prediction readiness endpoint verifying ONNX model
  session and running a real reference inference check.
- `GET /metrics`: Prometheus metrics scraping endpoint.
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
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_ONNX_PATH", "artifacts/model.onnx"))
DEFAULT_INFERENCE_LOG_PATH = Path(
    os.environ.get("INFERENCE_LOG_PATH", "data/inference_logs.csv")
)

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "year_built": (1970.0, 2024.0),
    "supplier_risk": (0.0, 1.0),
    "distance_to_risk_zone_km": (0.0, 80.0),
    "rainfall_index": (0.0, 1.0),
    "distance_to_coast_km": (0.0, 50.0),
    "crack_severity": (0.0, 10.0),
}
FEATURE_ORDER = list(FEATURE_BOUNDS.keys())

CANARY_PAYLOAD: dict[str, float] = {
    "year_built": 2004.0,
    "supplier_risk": 0.90,
    "distance_to_risk_zone_km": 5.0,
    "rainfall_index": 0.85,
    "distance_to_coast_km": 3.0,
    "crack_severity": 8.0,
}

# Prometheus Metrics
PREDICTIONS_TOTAL = Counter(
    "mica_predictions_total",
    "Total number of Donegal Mica risk predictions served",
    ["risk_tier"],
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "mica_prediction_latency_seconds",
    "Latency of ONNX model predictions in seconds",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
HEALTH_CHECK_FAILURES_TOTAL = Counter(
    "mica_health_check_failures_total",
    "Total number of failed /health/deep canary checks",
)
LAST_PREDICTED_SCORE = Gauge(
    "mica_last_predicted_score",
    "Most recent predicted Donegal mica_risk_score (0-10)",
)
FEATURE_GAUGES: dict[str, Gauge] = {
    col: Gauge(f"mica_feature_{col}", f"Most recent input value for feature {col}")
    for col in FEATURE_ORDER
}


def classify_risk_tier(score: float) -> tuple[str, bool]:
    """Map continuous mica_risk_score (0-10) to risk_tier and remediation_priority."""
    if score >= 7.0:
        return "HIGH", True
    if score >= 4.0:
        return "MODERATE", False
    return "LOW", False


def create_app(
    model_path: Path | None = None,
    inference_log_path: Path | None = None,
) -> Flask:
    """Application factory for the Donegal Mica Risk Flask service."""
    app = Flask(__name__, template_folder="templates")
    app.config["MODEL_ONNX_PATH"] = Path(model_path or DEFAULT_MODEL_PATH)
    app.config["INFERENCE_LOG_PATH"] = Path(
        inference_log_path or DEFAULT_INFERENCE_LOG_PATH
    )
    app.config["ORT_SESSION"] = None
    app.config["ORT_INPUT_NAME"] = None

    def _get_or_load_session() -> tuple[ort.InferenceSession | None, str | None, str | None]:
        """Lazy-load or return cached ONNX Runtime InferenceSession."""
        onnx_file: Path = app.config["MODEL_ONNX_PATH"]
        if not onnx_file.exists():
            return None, None, f"Model file not found at {onnx_file}"

        session = app.config.get("ORT_SESSION")
        input_name = app.config.get("ORT_INPUT_NAME")
        if session is None:
            try:
                session = ort.InferenceSession(
                    str(onnx_file),
                    providers=["CPUExecutionProvider"],
                )
                input_name = session.get_inputs()[0].name
                app.config["ORT_SESSION"] = session
                app.config["ORT_INPUT_NAME"] = input_name
            except Exception as exc:
                return None, None, f"Failed to initialize ONNX session: {exc}"
        return session, input_name, None

    # Pre-warm ONNX session on startup if model artifact already exists
    _get_or_load_session()

    def _run_onnx_inference(feature_dict: dict[str, float]) -> float:
        """Execute deterministic ONNX inference on validated feature dictionary."""
        session, input_name, err = _get_or_load_session()
        if session is None or input_name is None:
            raise RuntimeError(err or "ONNX session unavailable")

        row = np.array(
            [[float(feature_dict[col]) for col in FEATURE_ORDER]],
            dtype=np.float32,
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
        """Append prediction event to CSV log for Evidently continuous drift monitoring."""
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

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/health")
    def health() -> tuple[Response, int]:
        return jsonify({"status": "ok"}), 200

    @app.get("/health/deep")
    def health_deep() -> tuple[Response, int]:
        start_ns = time.perf_counter_ns()
        onnx_file: Path = app.config["MODEL_ONNX_PATH"]
        try:
            session, input_name, err = _get_or_load_session()
            if session is None or input_name is None:
                raise RuntimeError(err or "ONNX session not initialized")

            row = np.array(
                [[float(CANARY_PAYLOAD[col]) for col in FEATURE_ORDER]],
                dtype=np.float32,
            )
            raw_out = session.run(None, {input_name: row})[0]
            canary_score = float(np.asarray(raw_out).reshape(-1)[0])

            if not math.isfinite(canary_score) or not (0.0 <= canary_score <= 10.0):
                raise ValueError(
                    f"Canary score {canary_score} outside valid finite range [0.0, 10.0]"
                )

            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            tier, priority = classify_risk_tier(canary_score)

            return (
                jsonify(
                    {
                        "status": "healthy",
                        "model_path": str(onnx_file),
                        "session_initialized": True,
                        "canary_input": CANARY_PAYLOAD,
                        "canary_score": round(canary_score, 2),
                        "canary_risk_tier": tier,
                        "canary_remediation_priority": priority,
                        "canary_latency_ms": latency_ms,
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

    @app.post("/predict")
    def predict() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a valid JSON object"}), 400

        validated_features: dict[str, float] = {}
        errors: list[str] = []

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
            return jsonify({"error": "Validation failed", "details": errors}), 400

        start_time = time.perf_counter()
        try:
            score = _run_onnx_inference(validated_features)
        except Exception as exc:
            return jsonify({"error": f"Inference failure: {exc}"}), 503
        elapsed = time.perf_counter() - start_time

        risk_tier, remediation_priority = classify_risk_tier(score)

        # Update Prometheus metrics
        PREDICTIONS_TOTAL.labels(risk_tier=risk_tier).inc()
        PREDICTION_LATENCY_SECONDS.observe(elapsed)
        LAST_PREDICTED_SCORE.set(score)
        for col, val in validated_features.items():
            FEATURE_GAUGES[col].set(val)

        # Append prediction record to CSV log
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
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
