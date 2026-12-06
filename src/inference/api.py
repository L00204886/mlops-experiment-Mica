# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Pure JSON REST Inference & Health API (`src/inference/api.py`).

Responsibilities:
- Manages the cached ONNX Runtime `InferenceSession` (`InferenceEngine`)
- Exposes `GET /health` (Kubernetes `livenessProbe`)
- Exposes `GET /health/deep` (Canary `readinessProbe` + SHA-256 provenance check)
- Exposes `POST /predict` (Validates 6 features, runs ONNX inference, logs CSV)
- Exposes `GET /logs/recent` (Exports organic feature vectors with `y_hat` stripped for Stage 1 drift retraining)
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

from flask import Blueprint, Flask, Response, jsonify, request
import numpy as np
import onnxruntime as ort

from src.common.domain import (
    CANARY_PAYLOAD,
    FEATURE_BOUNDS,
    FEATURE_ORDER,
    classify_risk_tier,
    compute_file_sha256,
    detect_major_minor,
    drift_settings,
    load_metadata,
)
from src.monitoring.metrics import (
    CANARY_LATENCY_GAUGE,
    MODEL_ALIGNMENT_GAUGE,
    PREDICTION_LATENCY_SECONDS,
    PREDICTIONS_TOTAL,
    load_csv_columns,
    set_build_info_gauge,
)


# ==============================================================================
# 1. ONNX Runtime Inference Engine & CSV Prediction Logger
# ==============================================================================
class InferenceEngine:
    """Thread-safe wrapper around ONNX Runtime CPU inference and CSV event logging."""

    def __init__(self, model_path: Path, inference_log_path: Path) -> None:
        self.model_path = model_path
        self.inference_log_path = inference_log_path
        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None
        self._onnx_sha256: str = ""
        self._baked_meta: dict[str, Any] = {}
        # Pre-warm ONNX session and baked provenance cache at startup
        self.get_or_load_session()
        self._load_baked_metadata()

    def _load_baked_metadata(self) -> None:
        """Cache baked `model_metadata.json` and ONNX SHA-256 in memory for zero-I/O `/predict` responses."""
        self._onnx_sha256 = compute_file_sha256(self.model_path)
        self._baked_meta = load_metadata(self.model_path.parent / "model_metadata.json")

    @property
    def baked_meta(self) -> dict[str, Any]:
        """Baked `model_metadata.json` loaded once at startup (the image is immutable)."""
        return self._baked_meta

    @property
    def onnx_sha256(self) -> str:
        """SHA-256 of the baked `model.onnx`, computed once at startup."""
        return self._onnx_sha256

    def get_serving_metadata(self, app: Flask) -> dict[str, str]:
        """Return fast in-memory container and ONNX model provenance without external HTTP calls."""
        env_name = str(app.config.get("APP_ENVIRONMENT", os.environ.get("APP_ENVIRONMENT", "production")))
        mm = detect_major_minor(
            str(
                self._baked_meta.get("semver")
                or app.config.get("APP_VERSION")
                or os.environ.get("APP_VERSION")
                or ""
            )
        )
        raw_ver = (
            self._baked_meta.get("registered_model_version")
            or self._baked_meta.get("model_version")
            or "1"
        )
        ver_num = str(raw_ver).split(".")[-1].lstrip("v")
        model_ver = f"v{mm}.{ver_num}"
        container_ver = str(
            app.config.get("APP_VERSION")
            or os.environ.get("APP_VERSION")
            or self._baked_meta.get("release_tag")
            or f"{model_ver}-local"
        )
        image_repo = os.environ.get("IMAGE_NAME", "l00204886/donegal-mica-api")
        container_img = str(self._baked_meta.get("container_image") or f"{image_repo}:{container_ver}")
        alias = "testing" if env_name == "testing" else "production"
        return {
            "environment": env_name,
            "container_version": container_ver,
            "container_image": container_img,
            "model_version": model_ver,
            "mlflow_alias": alias,
            "onnx_sha256_short": self._onnx_sha256[:12] if self._onnx_sha256 else "",
        }

    def get_or_load_session(
        self,
    ) -> tuple[ort.InferenceSession | None, str | None, str | None]:
        """Return cached ONNX `InferenceSession` or initialize from `self.model_path`."""
        if not self.model_path.exists():
            return None, None, f"Model file not found at {self.model_path}"

        if self._session is None:
            try:
                self._session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
                self._input_name = self._session.get_inputs()[0].name
            except Exception as exc:
                return None, None, f"Failed to initialize ONNX session: {exc}"
        return self._session, self._input_name, None

    def predict_score(self, feature_dict: dict[str, float]) -> float:
        """Pack validated features in canonical `FEATURE_ORDER` and run ONNX inference."""
        session, input_name, err = self.get_or_load_session()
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

    def append_log(
        self,
        features: dict[str, float],
        score: float,
        risk_tier: str,
        remediation_priority: bool,
    ) -> None:
        """Append prediction event to CSV for downstream Evidently / KS drift checks."""
        self.inference_log_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = (
            self.inference_log_path.exists()
            and self.inference_log_path.stat().st_size > 0
        )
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
        with self.inference_log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_data)


# ==============================================================================
# 2. REST API Blueprint (`/health`, `/health/deep`, `/predict`)
# ==============================================================================
def create_api_blueprint(
    app: Flask,
    engine: InferenceEngine,
    provenance_fn: Callable[[], dict[str, Any]],
) -> Blueprint:
    """Create the REST API Blueprint (`/health`, `/health/deep`, `/predict`, `/logs/recent`)."""
    bp = Blueprint("inference_api", __name__)

    # Seed build provenance and canary heartbeat gauges at startup so first scrape is complete
    init_meta = engine.get_serving_metadata(app)
    set_build_info_gauge(
        semver=init_meta["model_version"],
        release_tag=init_meta["container_version"],
        mlflow_alias=init_meta["mlflow_alias"],
        onnx_sha256=init_meta["onnx_sha256_short"],
    )
    MODEL_ALIGNMENT_GAUGE.set(1.0)
    try:
        t0_ns = time.perf_counter_ns()
        engine.predict_score(CANARY_PAYLOAD)
        CANARY_LATENCY_GAUGE.set((time.perf_counter_ns() - t0_ns) / 1_000_000_000.0)
    except Exception:
        pass

    @bp.get("/health")
    def health() -> tuple[Response, int]:
        """Lightweight Kubernetes `livenessProbe`."""
        return jsonify({"status": "ok"}), 200

    @bp.get("/health/deep")
    def health_deep() -> tuple[Response, int]:
        """Deep Kubernetes `readinessProbe` running live 2004 Buncrana canary inference."""
        start_ns = time.perf_counter_ns()
        try:
            canary_score = engine.predict_score(CANARY_PAYLOAD)
            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            CANARY_LATENCY_GAUGE.set(latency_ms / 1000.0)
            tier, priority = classify_risk_tier(canary_score)
            provenance = provenance_fn()

            return (
                jsonify(
                    {
                        "status": "healthy",
                        "app_version": provenance["release_tag"],
                        "environment": provenance["environment"],
                        "model_path": str(engine.model_path),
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
            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            return (
                jsonify(
                    {
                        "status": "unhealthy",
                        "model_path": str(engine.model_path),
                        "session_initialized": False,
                        "error": str(exc),
                        "canary_latency_ms": latency_ms,
                    }
                ),
                503,
            )

    @bp.post("/predict")
    def predict() -> tuple[Response, int]:
        """Validate 6 physical features against I.S. 465 bounds and return risk score."""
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

        is_gate_probe = request.headers.get("X-Validation-Gate", "").lower() == "true"
        if errors:
            return jsonify({"error": "Validation failed", "details": errors}), 400

        start_time = time.perf_counter()
        try:
            score = engine.predict_score(validated_features)
        except Exception as exc:
            return jsonify({"error": f"Inference failure: {exc}"}), 503
        elapsed = time.perf_counter() - start_time

        # Synthetic-traffic isolation:
        # - `X-Validation-Gate: true` (Stage 3C CI probes) skips both counters and CSV logging.
        # - `X-Traffic-Source: ui-preset` records UI request/latency telemetry, but skips
        #   `inference_logs.csv` so preset demo clicks never trigger false drift retraining.
        traffic_source = request.headers.get("X-Traffic-Source", "organic").strip().lower() or "organic"
        is_synthetic = is_gate_probe or traffic_source in {"ui-preset", "ci-validation-gate", "synthetic"}

        risk_tier, remediation_priority = classify_risk_tier(score)
        if not is_gate_probe:
            PREDICTIONS_TOTAL.labels(risk_tier=risk_tier).inc()
            PREDICTION_LATENCY_SECONDS.observe(elapsed)
            if not is_synthetic:
                engine.append_log(validated_features, score, risk_tier, remediation_priority)
        serving_meta = engine.get_serving_metadata(app)
        return (
            jsonify(
                {
                    "mica_risk_score": round(score, 2),
                    "risk_tier": risk_tier,
                    "remediation_priority": remediation_priority,
                    "latency_ms": round(elapsed * 1000.0, 3),
                    "traffic_source": "ci-validation-gate" if is_gate_probe else traffic_source,
                    "drift_logged": not is_synthetic,
                    "model_version": serving_meta["model_version"],
                    "container_version": serving_meta["container_version"],
                    "serving_metadata": serving_meta,
                    "features": validated_features,
                }
            ),
            200,
        )

    @bp.get("/logs/recent")
    def recent_logs() -> tuple[Response, int]:
        """Export recent organic feature vectors (stripping `y_hat` predictions) for Stage 1 drift retraining."""
        cfg = drift_settings()
        try:
            limit = max(1, min(int(request.args.get("limit", cfg.window_size)), 1000))
        except (TypeError, ValueError):
            limit = cfg.window_size

        _, raw_rows = load_csv_columns(engine.inference_log_path, lookback_days=cfg.lookback_days)

        # Strip `mica_risk_score`, `risk_tier`, and `remediation_priority` (`y_hat`) at the API
        # boundary so downstream retraining never self-trains on the old model's predictions.
        clean_rows: list[dict[str, Any]] = []
        for row in raw_rows[-limit:]:
            try:
                clean_rows.append(
                    {
                        "timestamp_utc": str(row.get("timestamp_utc") or ""),
                        **{col: float(row[col]) for col in FEATURE_ORDER},
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue

        env_name = str(
            app.config.get("APP_ENVIRONMENT", os.environ.get("APP_ENVIRONMENT", "production"))
        )
        return (
            jsonify(
                {
                    "environment": env_name,
                    "pod": os.environ.get("HOSTNAME", "local"),
                    "count": len(clean_rows),
                    "rows": clean_rows,
                }
            ),
            200,
        )

    return bp
