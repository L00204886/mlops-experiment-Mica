# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Drift Traffic Simulator Blueprint (`src/monitoring/simulator.py`).

Isolated Flask Blueprint (`monitoring_simulator`) serving:
- `GET /monitor`:                   Interactive Drift & Retraining Simulator UI (`templates/monitor.html`)
- `GET /monitor/drift-report`:      Live HTML Kolmogorov-Smirnov distribution report
- `GET /api/monitor/status`:        Unified health, drift, MLflow Registry & provenance status
- `POST /api/monitor/inject-drift`: Generates normal/mild/severe traffic scenarios
- `POST /api/monitor/reset-drift`:  Restores clean baseline traffic window (0% drift)
- `POST /api/monitor/retrain`:      Executes closed-loop `@testing` -> `@production` + GitOps + CI build
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Callable

from flask import Blueprint, Flask, Response, jsonify, render_template, request
import numpy as np

from src.common.domain import CANARY_PAYLOAD, FEATURE_ORDER, classify_risk_tier
from src.monitoring.metrics import (
    DEFAULT_DRIFT_WINDOW_SIZE,
    FEATURE_GAUGES,
    LAST_PREDICTED_SCORE,
    PREDICTION_LATENCY_SECONDS,
    PREDICTIONS_TOTAL,
    evaluate_live_drift_gauges,
    load_csv_columns,
)
from src.monitoring.retrain_ops import (
    RetrainCoordinator,
    broadcast_to_peer_pods,
    render_live_drift_html,
)


def create_simulator_controller(
    app: Flask,
    predict_score_fn: Callable[[dict[str, float]], float],
    append_log_fn: Callable[[dict[str, float], float, str, bool], None],
) -> tuple[
    Blueprint,
    Callable[[], dict[str, Any]],
    Callable[[], dict[str, Any]],
    Callable[[Callable[[], tuple[Response, int]]], None],
]:
    """Create `/monitor` Simulator Blueprint and return `(bp, provenance_fn, drift_fn, bind_health_fn)`."""
    bp = Blueprint("monitoring_simulator", __name__, template_folder="templates")
    health_deep_holder: dict[str, Callable[[], tuple[Response, int]] | None] = {"fn": None}

    app.config.setdefault("APP_ENVIRONMENT", os.environ.get("APP_ENVIRONMENT", "production"))
    app.config.setdefault("AUTO_RETRAIN_ENABLED", app.config["APP_ENVIRONMENT"] == "production")
    app.config.setdefault("RETRAIN_HISTORY", [])
    app.config.setdefault("LAST_RETRAIN_DISPATCH_TS", 0.0)
    app.config.setdefault("LAST_DISPATCH_INFO", {})
    app.config.setdefault("CONTRACT_VIOLATION_COUNT", 0)
    app.config.setdefault("ACTIVE_SCENARIO", "normal")
    app.config.setdefault("MAJOR_MINOR", "1.2")
    app.config.setdefault("APP_VERSION", os.environ.get("APP_VERSION", "v1.2.1-g2907251"))
    app.config.setdefault(
        "ACTIVE_CANDIDATE",
        {
            "version": "1",
            "semver": "v1.2.1",
            "release_tag": app.config["APP_VERSION"],
            "run_id": "",
            "pre_drift_share": 0.0,
        },
    )
    app.config.setdefault(
        "LAST_GITOPS_SYNC",
        {
            "testing_commit": "",
            "production_commit": "",
            "testing_version": app.config["APP_VERSION"],
            "production_version": app.config["APP_VERSION"],
        },
    )
    app.config.setdefault(
        "PIPELINE_STATE",
        {
            "state": "IDLE",
            "step": 0,
            "label": "Idle — Monitoring Live Traffic",
            "last_completed_utc": None,
        },
    )

    def bind_health_deep(fn: Callable[[], tuple[Response, int]]) -> None:
        health_deep_holder["fn"] = fn

    def refresh_drift(update_html: bool = False) -> dict[str, Any]:
        summary = evaluate_live_drift_gauges(
            reference_path=app.config["REFERENCE_DATA_PATH"],
            inference_log_path=app.config["INFERENCE_LOG_PATH"],
            active_scenario=app.config["ACTIVE_SCENARIO"],
        )
        if update_html:
            report_file: Path = app.config["DRIFT_REPORT_PATH"]
            report_file.parent.mkdir(parents=True, exist_ok=True)
            report_file.write_text(render_live_drift_html(summary), encoding="utf-8")
        return summary

    ops = RetrainCoordinator(app, predict_score_fn, append_log_fn, refresh_drift)
    refresh_drift(update_html=False)
    ops.get_model_provenance()

    @bp.get("/monitor")
    def monitor_dashboard() -> str:
        return render_template("monitor.html")

    @bp.get("/monitor/drift-report")
    def monitor_drift_report() -> Response:
        return Response(render_live_drift_html(refresh_drift(update_html=False)), mimetype="text/html")

    @bp.get("/api/monitor/status")
    def monitor_status() -> tuple[Response, int]:
        drift_summary = refresh_drift(update_html=False)
        h_fn = health_deep_holder["fn"]
        if h_fn is not None:
            deep_resp, deep_code = h_fn()
            deep_data = deep_resp.get_json()
        else:
            deep_code, deep_data = 200, {"status": "healthy", "canary_latency_ms": 0.2}

        mlflow_state = ops.fetch_mlflow_registry_state()
        provenance = ops.get_model_provenance(mlflow_state)

        alerts = [
            {
                "name": "MicaDataDriftDetected",
                "severity": "CRITICAL",
                "category": "Data Drift",
                "expr": 'max(mica_drift_share{environment="production"}) >= 0.30',
                "state": "FIRING" if drift_summary["drift_detected"] else "OK",
                "value": f"{int(round(drift_summary['drift_share'] * 100))}% ({drift_summary['drifted_count']}/{drift_summary['total_features']} features)",
                "description": "Triggers closed-loop retraining when >= 30% of production features drift from reference baseline.",
            },
            {
                "name": "MicaCanaryHealthFailed",
                "severity": "CRITICAL",
                "category": "Model Canary Health",
                "expr": 'sum(mica_health_check_failures_total{environment="production"}) > 0',
                "state": "OK" if deep_code == 200 else "FIRING",
                "value": f"{deep_data.get('status', 'unknown').upper()} ({deep_data.get('canary_latency_ms', '?')} ms)",
                "description": "Verifies production ONNX Runtime InferenceSession with live 2004 Buncrana high-risk canary property.",
            },
            {
                "name": "MicaHighLatencyP95",
                "severity": "WARNING",
                "category": "Latency SLO",
                "expr": 'P95 latency{environment="production"} > 5.0 ms',
                "state": "OK" if float(deep_data.get("canary_latency_ms", 0.0)) <= 5.0 else "FIRING",
                "value": f"{deep_data.get('canary_latency_ms', 0.0)} ms (SLO <= 5.0 ms)",
                "description": "Monitors sub-5ms production ONNX Runtime CPU inference SLO.",
            },
            {
                "name": "MicaHighRiskSpike",
                "severity": "WARNING",
                "category": "Prediction Shift",
                "expr": 'max(mica_high_risk_ratio{environment="production"}) > 0.65',
                "state": "FIRING" if drift_summary["high_risk_ratio"] > 0.65 else "OK",
                "value": f"{int(round(drift_summary['high_risk_ratio'] * 100))}% HIGH risk",
                "description": "Alerts when production HIGH risk predictions (>= 7.0) exceed 65% of active traffic window.",
            },
        ]

        is_prod = str(app.config.get("APP_ENVIRONMENT", "production")) == "production"
        prod_host = os.environ.get("APP_HOST", "mica-prod.localtest.me")
        if not is_prod:
            for a in alerts:
                a["state"] = "MONITORED IN PROD ONLY"

        return (
            jsonify(
                {
                    "status": "ok",
                    "environment": str(app.config.get("APP_ENVIRONMENT", "production")),
                    "production_monitor_url": f"https://{prod_host}/monitor",
                    "canary_health": deep_data,
                    "drift": drift_summary,
                    "mlflow_registry": mlflow_state,
                    "model_provenance": provenance,
                    "alerts": alerts,
                    "firing_alerts_count": sum(1 for a in alerts if a["state"] == "FIRING") if is_prod else 0,
                    "auto_retrain_enabled": bool(app.config["AUTO_RETRAIN_ENABLED"]) if is_prod else False,
                    "pipeline_state": app.config["PIPELINE_STATE"],
                    "contract_violations_total": int(app.config["CONTRACT_VIOLATION_COUNT"]),
                    "retrain_history": app.config["RETRAIN_HISTORY"],
                    "external_dashboards": {
                        "grafana": "https://grafana.localtest.me",
                        "prometheus": "https://prometheus.localtest.me",
                        "mlflow": "https://mlflow.localtest.me",
                        "argocd": "https://argocd.localtest.me",
                    },
                }
            ),
            200,
        )

    @bp.post("/api/monitor/inject-drift")
    def monitor_inject_drift() -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        is_peer = bool(body.get("peer_sync", False))
        scenario = str(body.get("scenario", "severe")).lower()
        default_cohort = int(os.environ.get("DRIFT_WINDOW_SIZE", str(DEFAULT_DRIFT_WINDOW_SIZE)))
        n_samples = int(min(max(int(body.get("samples", default_cohort)), 15), 1000))
        is_prod = str(app.config.get("APP_ENVIRONMENT", "production")) == "production"
        if "auto_retrain" in body and is_prod:
            app.config["AUTO_RETRAIN_ENABLED"] = bool(body["auto_retrain"])
        step_by_step_ui = bool(body.get("step_by_step_ui", False))

        _, ref_rows = load_csv_columns(app.config["REFERENCE_DATA_PATH"])
        log_path: Path = app.config["INFERENCE_LOG_PATH"]
        if log_path.exists():
            log_path.unlink()

        rng = np.random.default_rng(42)
        injected_scores: list[float] = []
        app.config["ACTIVE_SCENARIO"] = scenario

        for idx in range(n_samples):
            base_row = ref_rows[idx % len(ref_rows)] if ref_rows else CANARY_PAYLOAD
            if scenario == "normal":
                sample = {col: float(base_row[col]) for col in FEATURE_ORDER}
            elif scenario == "mild":
                sample = {col: float(base_row[col]) for col in FEATURE_ORDER}
                sample["crack_severity"] = float(np.clip(sample["crack_severity"] + 4.8, 6.8, 9.8))
            else:
                sample = {
                    "year_built": float(rng.integers(1999, 2007)),
                    "supplier_risk": float(np.round(rng.uniform(0.82, 0.99), 3)),
                    "distance_to_risk_zone_km": float(np.round(rng.uniform(0.8, 7.5), 2)),
                    "rainfall_index": float(np.round(rng.uniform(0.82, 0.98), 3)),
                    "distance_to_coast_km": float(np.round(rng.uniform(0.5, 4.5), 2)),
                    "crack_severity": float(np.round(rng.uniform(7.5, 9.9), 2)),
                }

            start_t = time.perf_counter()
            score = predict_score_fn(sample)
            elapsed = time.perf_counter() - start_t
            tier, priority = classify_risk_tier(score)

            if not is_peer:
                PREDICTIONS_TOTAL.labels(risk_tier=tier).inc()
                PREDICTION_LATENCY_SECONDS.observe(elapsed)
            LAST_PREDICTED_SCORE.set(score)
            for col, val in sample.items():
                FEATURE_GAUGES[col].set(val)
            append_log_fn(sample, score, tier, priority)
            injected_scores.append(score)

        if not is_peer:
            broadcast_to_peer_pods(
                "/api/monitor/inject-drift",
                {
                    "scenario": scenario,
                    "samples": n_samples,
                    "auto_retrain": app.config["AUTO_RETRAIN_ENABLED"],
                    "step_by_step_ui": True,
                },
                env_name=str(app.config.get("APP_ENVIRONMENT", "production")),
            )

        drift_summary = refresh_drift(update_html=True)
        retrain_event = None

        if is_prod and drift_summary["drift_detected"] and app.config["AUTO_RETRAIN_ENABLED"]:
            if step_by_step_ui or is_peer:
                app.config["PIPELINE_STATE"] = {
                    "state": "RUNNING",
                    "step": 1,
                    "label": "Step 1/4 — Drift Gate Tripped (100% >= 30%), Auto-Healing...",
                    "last_completed_utc": None,
                }
            else:
                retrain_event = ops.execute_closed_loop_retraining(
                    trigger_source="auto_drift_threshold",
                    pre_drift_share=drift_summary["drift_share"],
                    resolve_drift=bool(body.get("auto_resolve", False)),
                    stage="full",
                )
        else:
            app.config["PIPELINE_STATE"] = {
                "state": "IDLE",
                "step": 0,
                "label": (
                    "Idle — Mild Warning Below 30% Gate (No Retrain Needed)"
                    if drift_summary["drifted_count"] > 0
                    else "Idle — Healthy Baseline Traffic (0% Drift)"
                ),
                "last_completed_utc": app.config["PIPELINE_STATE"].get("last_completed_utc"),
            }

        return (
            jsonify(
                {
                    "status": "scenario_applied",
                    "scenario": scenario,
                    "injected_samples": n_samples,
                    "mean_injected_score": round(float(np.mean(injected_scores)), 2),
                    "drift": drift_summary,
                    "auto_retrain_triggered": is_prod
                    and (
                        retrain_event is not None
                        or (drift_summary["drift_detected"] and app.config["AUTO_RETRAIN_ENABLED"])
                    ),
                    "retrain_event": retrain_event,
                    "pipeline_state": app.config["PIPELINE_STATE"],
                }
            ),
            200,
        )

    @bp.post("/api/monitor/reset-drift")
    def monitor_reset_drift() -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        is_peer = bool(body.get("peer_sync", False))
        ops.seed_baseline_window()
        app.config["ACTIVE_SCENARIO"] = "normal"
        if isinstance(body.get("pipeline_state"), dict):
            app.config["PIPELINE_STATE"] = body["pipeline_state"]
        else:
            app.config["PIPELINE_STATE"] = {
                "state": "IDLE",
                "step": 0,
                "label": "Idle — Baseline Restored (0% Drift)",
                "last_completed_utc": app.config["PIPELINE_STATE"].get("last_completed_utc"),
            }
        if isinstance(body.get("event_record"), dict):
            history: list[dict[str, Any]] = app.config["RETRAIN_HISTORY"]
            history.insert(0, body["event_record"])
            del history[10:]
        if not is_peer:
            broadcast_to_peer_pods(
                "/api/monitor/reset-drift",
                {"pipeline_state": app.config["PIPELINE_STATE"]},
                env_name=str(app.config.get("APP_ENVIRONMENT", "production")),
            )
        return (
            jsonify(
                {
                    "status": "baseline_restored",
                    "drift": refresh_drift(update_html=True),
                    "pipeline_state": app.config["PIPELINE_STATE"],
                }
            ),
            200,
        )

    @bp.post("/api/monitor/retrain")
    def monitor_retrain() -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        if str(app.config.get("APP_ENVIRONMENT", "production")) != "production":
            prod_host = os.environ.get("APP_HOST", "mica-prod.localtest.me")
            return (
                jsonify(
                    {
                        "status": "blocked_non_production",
                        "message": f"Closed-loop Auto-Heal retraining runs strictly on production (https://{prod_host}/monitor).",
                    }
                ),
                200,
            )
        if "auto_retrain" in body and not body.get("trigger_now", True):
            app.config["AUTO_RETRAIN_ENABLED"] = bool(body["auto_retrain"])
            return jsonify({"status": "updated", "auto_retrain_enabled": app.config["AUTO_RETRAIN_ENABLED"]}), 200

        stage = str(body.get("stage", "full")).lower()
        pre_summary = refresh_drift(update_html=False)
        resolve_drift = bool(body.get("resolve_drift", True))

        if stage in ("candidate", "validate_testing"):
            step_result = ops.execute_closed_loop_retraining(
                trigger_source=str(body.get("source", "closed_loop_auto_heal")),
                pre_drift_share=pre_summary["drift_share"],
                resolve_drift=False,
                stage=stage,
            )
            return (
                jsonify(
                    {
                        "status": f"stage_{stage}_complete",
                        "step_result": step_result,
                        "mlflow_registry": step_result.get("mlflow_registry"),
                        "pipeline_state": app.config["PIPELINE_STATE"],
                    }
                ),
                200,
            )

        event = ops.execute_closed_loop_retraining(
            trigger_source=str(body.get("source", "closed_loop_auto_heal")),
            pre_drift_share=pre_summary["drift_share"],
            resolve_drift=resolve_drift,
            stage=stage,
        )
        return (
            jsonify(
                {
                    "status": "retraining_completed" if resolve_drift else "retraining_triggered",
                    "retrain_event": event,
                    "pre_drift": pre_summary,
                    "drift": refresh_drift(update_html=True),
                    "mlflow_registry": ops.fetch_mlflow_registry_state(),
                    "pipeline_state": app.config["PIPELINE_STATE"],
                }
            ),
            200,
        )

    return bp, ops.get_model_provenance, lambda: refresh_drift(False), bind_health_deep
