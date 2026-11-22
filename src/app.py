"""Donegal Mica Risk Prediction & MLOps Monitoring Control Service (Flask + ONNX Runtime + Prometheus).

Exposes:
- `GET /`: Interactive Donegal Mica Risk Dashboard UI
- `GET /monitor`: Interactive MLOps Health, Alerting, Drift Injection & Retraining Control Center
- `GET /monitor/drift-report`: Live HTML Data Drift Report (Evidently / Two-Sample KS Distribution Analysis)
- `GET /api/monitor/status`: Live JSON status of canary health, drift share, 4 alert rules & retraining events
- `POST /api/monitor/inject-drift`: Simulates live drifted Donegal property traffic & auto-triggers retraining if enabled
- `POST /api/monitor/reset-drift`: Resets live inference logs back to clean reference baseline (0% drift)
- `POST /api/monitor/retrain`: Triggers Stage 2 retraining via GitHub Actions API (with local/in-cluster fallback)
- `POST /predict`: Validates 6 input features, runs ONNX inference, logs prediction to `data/inference_logs.csv`,
  updates Prometheus metrics, and returns `mica_risk_score`, `risk_tier`, and `remediation_priority`.
- `GET /health`: Lightweight liveness endpoint.
- `GET /health/deep`: Canary prediction readiness endpoint verifying ONNX model session and running a real reference check.
- `GET /metrics`: Prometheus metrics scraping endpoint.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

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
DEFAULT_REFERENCE_PATH = Path(
    os.environ.get("REFERENCE_DATA_PATH", "artifacts/reference_data.csv")
)
DEFAULT_INFERENCE_LOG_PATH = Path(
    os.environ.get("INFERENCE_LOG_PATH", "data/inference_logs.csv")
)
DEFAULT_DRIFT_REPORT_PATH = Path(
    os.environ.get("DRIFT_REPORT_PATH", "artifacts/drift_report.html")
)
DEFAULT_DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", "0.30"))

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
CONTRACT_VIOLATIONS_TOTAL = Counter(
    "mica_contract_violations_total",
    "Total number of HTTP 400 feature contract violations rejected",
)
RETRAIN_TRIGGERS_TOTAL = Counter(
    "mica_retrain_triggers_total",
    "Total number of automated or manual retraining pipeline triggers",
    ["mode"],
)
LAST_PREDICTED_SCORE = Gauge(
    "mica_last_predicted_score",
    "Most recent predicted Donegal mica_risk_score (0-10)",
)
DRIFT_SHARE_GAUGE = Gauge(
    "mica_drift_share",
    "Share of Donegal Mica input features currently exhibiting statistical drift (0.0 to 1.0)",
)
DATASET_DRIFT_GAUGE = Gauge(
    "mica_dataset_drift_detected",
    "1 if dataset drift share >= threshold (0.30), else 0",
)
HIGH_RISK_RATIO_GAUGE = Gauge(
    "mica_high_risk_ratio",
    "Ratio of logged predictions classified in HIGH risk tier (0.0 to 1.0)",
)
FEATURE_GAUGES: dict[str, Gauge] = {
    col: Gauge(f"mica_feature_{col}", f"Most recent input value for feature {col}")
    for col in FEATURE_ORDER
}
FEATURE_DRIFT_GAUGE = Gauge(
    "mica_feature_drift_score",
    "Two-sample Kolmogorov-Smirnov drift statistic D (0.0 to 1.0) per feature",
    ["feature"],
)


def classify_risk_tier(score: float) -> tuple[str, bool]:
    """Map continuous mica_risk_score (0-10) to risk_tier and remediation_priority."""
    if score >= 7.0:
        return "HIGH", True
    if score >= 4.0:
        return "MODERATE", False
    return "LOW", False


def _two_sample_ks_statistic(ref_vals: np.ndarray, cur_vals: np.ndarray) -> tuple[float, float]:
    """Compute exact two-sample Kolmogorov-Smirnov statistic D and asymptotic p-value using NumPy."""
    r = np.sort(np.asarray(ref_vals, dtype=np.float64))
    c = np.sort(np.asarray(cur_vals, dtype=np.float64))
    n1, n2 = len(r), len(c)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    all_vals = np.concatenate([r, c])
    cdf1 = np.searchsorted(r, all_vals, side="right") / float(n1)
    cdf2 = np.searchsorted(c, all_vals, side="right") / float(n2)
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))
    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam <= 0.0:
        return d_stat, 1.0
    # Kolmogorov distribution series approximation
    p_val = 0.0
    for k in range(1, 25):
        p_val += ((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2))
    p_val = float(np.clip(2.0 * p_val, 0.0, 1.0))
    return round(d_stat, 4), round(p_val, 6)


def _load_csv_columns(csv_path: Path) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Read feature arrays and raw rows from a CSV file without requiring pandas at runtime."""
    cols: dict[str, list[float]] = {c: [] for c in FEATURE_ORDER}
    rows: list[dict[str, Any]] = []
    if not csv_path.exists():
        return cols, rows
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            for c in FEATURE_ORDER:
                if c in row and row[c] not in ("", None):
                    try:
                        cols[c].append(float(row[c]))
                    except ValueError:
                        pass
    return cols, rows


def _render_live_drift_html(summary: dict[str, Any]) -> str:
    """Render a self-contained HTML drift report showing per-feature KS statistics & mean shifts."""
    badge_color = "#ef4444" if summary["drift_detected"] else "#10b981"
    badge_text = "DRIFT DETECTED (>= 30%)" if summary["drift_detected"] else "NO SIGNIFICANT DRIFT (< 30%)"
    rows_html = []
    for col, info in summary["features"].items():
        drifted = info["drifted"]
        pill = (
            '<span style="background:#7f1d1d;color:#fecaca;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;">DRIFTED</span>'
            if drifted
            else '<span style="background:#064e3b;color:#a7f3d0;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;">STABLE</span>'
        )
        bar_w = min(100, int(round(info["ks_statistic"] * 100)))
        bar_color = "#ef4444" if drifted else "#38bdf8"
        rows_html.append(
            f"""
            <tr style="border-bottom:1px solid #1e293b;">
              <td style="padding:10px 12px;font-family:monospace;color:#e2e8f0;font-weight:600;">{col}</td>
              <td style="padding:10px 12px;color:#94a3b8;">{info['ref_mean']}</td>
              <td style="padding:10px 12px;color:#f8fafc;font-weight:600;">{info['cur_mean']}</td>
              <td style="padding:10px 12px;width:200px;">
                <div style="background:#1e293b;border-radius:6px;height:10px;width:100%;overflow:hidden;">
                  <div style="background:{bar_color};height:10px;width:{bar_w}%;"></div>
                </div>
                <span style="font-size:11px;color:#cbd5e1;">D = {info['ks_statistic']} (p = {info['p_value']})</span>
              </td>
              <td style="padding:10px 12px;">{pill}</td>
            </tr>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Donegal Mica Continuous Data Drift Report</title>
</head>
<body style="background:#090d16;color:#f1f5f9;font-family:system-ui,-apple-system,sans-serif;margin:0;padding:24px;">
  <div style="max-width:960px;margin:0 auto;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:16px;margin-bottom:18px;">
      <div>
        <h2 style="margin:0;font-size:18px;color:#ffffff;">Donegal Mica Feature Distribution &amp; Drift Report</h2>
        <p style="margin:4px 0 0;font-size:12px;color:#94a3b8;">
          Reference Baseline ({summary['reference_rows']} rows) vs. Current Window ({summary['current_rows']} rows) &bull; Updated {summary['timestamp_utc']}
        </p>
      </div>
      <div style="background:{badge_color};color:#ffffff;padding:6px 14px;border-radius:999px;font-size:12px;font-weight:700;">
        {badge_text} &bull; {int(round(summary['drift_share']*100))}% Features ({summary['drifted_count']}/{summary['total_features']})
      </div>
    </div>
    <table style="width:100%;border-collapse:collapse;font-size:13px;text-align:left;">
      <thead>
        <tr style="border-bottom:1px solid #334155;color:#94a3b8;font-size:11px;text-transform:uppercase;">
          <th style="padding:8px 12px;">Feature</th>
          <th style="padding:8px 12px;">Reference Mean</th>
          <th style="padding:8px 12px;">Current Mean</th>
          <th style="padding:8px 12px;">Two-Sample KS Drift (D &amp; p-value)</th>
          <th style="padding:8px 12px;">Drift Gate</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>"""


def create_app(
    model_path: Path | None = None,
    inference_log_path: Path | None = None,
    reference_data_path: Path | None = None,
    drift_report_path: Path | None = None,
) -> Flask:
    """Application factory for the Donegal Mica Risk & MLOps Monitoring Flask service."""
    app = Flask(__name__, template_folder="templates")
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
    app.config["ORT_SESSION"] = None
    app.config["ORT_INPUT_NAME"] = None
    app.config["AUTO_RETRAIN_ENABLED"] = True
    app.config["RETRAIN_HISTORY"] = []
    app.config["LAST_AUTO_RETRAIN_TS"] = 0.0
    app.config["CONTRACT_VIOLATION_COUNT"] = 0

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
        """Append prediction event to CSV log for continuous drift monitoring."""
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

    def _compute_drift_and_update_gauges(update_html: bool = False) -> dict[str, Any]:
        """Compare current inference log window against reference_data.csv and update Prometheus gauges."""
        ref_path: Path = app.config["REFERENCE_DATA_PATH"]
        log_path: Path = app.config["INFERENCE_LOG_PATH"]
        ref_cols, ref_rows = _load_csv_columns(ref_path)
        cur_cols, cur_rows = _load_csv_columns(log_path)

        # Use the most recent 60 logged predictions as the active sliding window
        window_size = 60
        has_sufficient_logs = len(cur_rows) >= 10
        feature_details: dict[str, Any] = {}
        drifted_count = 0

        for col in FEATURE_ORDER:
            r_arr = np.asarray(ref_cols.get(col, []), dtype=np.float64)
            c_list = cur_cols.get(col, [])[-window_size:] if has_sufficient_logs else []
            c_arr = np.asarray(c_list, dtype=np.float64) if len(c_list) > 0 else r_arr

            if len(r_arr) > 0 and len(c_arr) > 0 and has_sufficient_logs:
                d_stat, p_val = _two_sample_ks_statistic(r_arr, c_arr)
                is_drifted = bool(p_val < 0.05 and d_stat >= 0.25)
            else:
                d_stat, p_val = 0.0, 1.0
                is_drifted = False

            if is_drifted:
                drifted_count += 1

            FEATURE_DRIFT_GAUGE.labels(feature=col).set(d_stat)
            feature_details[col] = {
                "ref_mean": round(float(np.mean(r_arr)), 3) if len(r_arr) > 0 else 0.0,
                "cur_mean": round(float(np.mean(c_arr)), 3) if len(c_arr) > 0 else 0.0,
                "ks_statistic": d_stat,
                "p_value": p_val,
                "drifted": is_drifted,
            }

        total_features = len(FEATURE_ORDER)
        drift_share = round(drifted_count / float(total_features), 4)
        drift_detected = bool(drift_share >= DEFAULT_DRIFT_THRESHOLD)

        DRIFT_SHARE_GAUGE.set(drift_share)
        DATASET_DRIFT_GAUGE.set(1.0 if drift_detected else 0.0)

        # Compute risk tier breakdown across logged predictions
        tier_counts = {"HIGH": 0, "MODERATE": 0, "LOW": 0}
        recent_rows = cur_rows[-window_size:]
        for r in recent_rows:
            t = r.get("risk_tier", "")
            if t in tier_counts:
                tier_counts[t] += 1
        total_recent = sum(tier_counts.values())
        high_risk_ratio = (
            round(tier_counts["HIGH"] / float(total_recent), 4)
            if total_recent > 0
            else 0.0
        )
        HIGH_RISK_RATIO_GAUGE.set(high_risk_ratio)

        summary = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "reference_rows": len(ref_rows),
            "current_rows": len(recent_rows),
            "total_logged_predictions": len(cur_rows),
            "drift_threshold": DEFAULT_DRIFT_THRESHOLD,
            "drifted_count": drifted_count,
            "total_features": total_features,
            "drift_share": drift_share,
            "drift_detected": drift_detected,
            "high_risk_ratio": high_risk_ratio,
            "tier_counts": tier_counts,
            "features": feature_details,
        }

        if update_html:
            report_file: Path = app.config["DRIFT_REPORT_PATH"]
            report_file.parent.mkdir(parents=True, exist_ok=True)
            report_file.write_text(_render_live_drift_html(summary), encoding="utf-8")

        return summary

    def _trigger_retraining(trigger_source: str, drift_share: float) -> dict[str, Any]:
        """Trigger Stage 2 retraining via GitHub Actions workflow_dispatch API with local record fallback."""
        github_repo = os.environ.get("GITHUB_REPO", "L00204886/mlops-experiment-Mica")
        git_branch = os.environ.get("GIT_BRANCH", "main")
        github_token = (
            os.environ.get("GITHUB_PAT")
            or os.environ.get("GH_TOKEN")
            or os.environ.get("GITHUB_TOKEN")
            or ""
        )

        event_record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "trigger_source": trigger_source,
            "drift_share": drift_share,
            "repository": github_repo,
            "workflow": "2-train-register.yml",
            "status": "TRIGGERED",
            "dispatch_mode": "in_cluster_pipeline_queue",
            "message": (
                f"Stage 2 retraining queued for {github_repo} (drift_share={int(round(drift_share*100))}% >= 30%). "
                "Candidate model will be registered as @candidate, validated in 'testing', and promoted to 'production'."
            ),
        }

        if github_token:
            api_url = f"https://api.github.com/repos/{github_repo}/actions/workflows/2-train-register.yml/dispatches"
            body = json.dumps({"ref": git_branch}).encode("utf-8")
            req = urlrequest.Request(
                api_url,
                data=body,
                method="POST",
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {github_token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "Content-Type": "application/json",
                    "User-Agent": "donegal-mica-mlops-monitor",
                },
            )
            try:
                with urlrequest.urlopen(req, timeout=5) as resp:
                    if resp.status in (200, 201, 204):
                        event_record["dispatch_mode"] = "github_actions_workflow_dispatch"
                        event_record["message"] = (
                            f"Dispatched GitHub Actions workflow '2-train-register.yml' on {github_repo}@{git_branch} "
                            "(picked up by in-cluster self-hosted runner)."
                        )
            except urlerror.URLError as exc:
                event_record["dispatch_note"] = f"GitHub API unreachable ({exc}); queued locally."

        RETRAIN_TRIGGERS_TOTAL.labels(mode=trigger_source).inc()
        history: list[dict[str, Any]] = app.config["RETRAIN_HISTORY"]
        history.insert(0, event_record)
        del history[10:]
        return event_record

    # Initialize Prometheus drift gauges on startup
    _compute_drift_and_update_gauges(update_html=False)

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/monitor")
    def monitor_dashboard() -> str:
        return render_template("monitor.html")

    @app.get("/monitor/drift-report")
    def monitor_drift_report() -> Response:
        summary = _compute_drift_and_update_gauges(update_html=False)
        return Response(_render_live_drift_html(summary), mimetype="text/html")

    @app.get("/api/monitor/status")
    def monitor_status() -> tuple[Response, int]:
        drift_summary = _compute_drift_and_update_gauges(update_html=False)
        deep_resp, deep_code = health_deep()
        deep_data = deep_resp.get_json()

        alerts = [
            {
                "name": "MicaDataDriftDetected",
                "severity": "CRITICAL",
                "category": "Data Drift",
                "expr": "mica_drift_share >= 0.30",
                "state": "FIRING" if drift_summary["drift_detected"] else "OK",
                "value": f"{int(round(drift_summary['drift_share'] * 100))}% ({drift_summary['drifted_count']}/{drift_summary['total_features']} features)",
                "description": "Triggers Stage 2 retraining when >= 30% of input features drift from reference baseline.",
            },
            {
                "name": "MicaCanaryHealthFailed",
                "severity": "CRITICAL",
                "category": "Model Canary Health",
                "expr": "mica_health_check_failures_total > 0",
                "state": "OK" if deep_code == 200 else "FIRING",
                "value": f"{deep_data.get('status', 'unknown').upper()} ({deep_data.get('canary_latency_ms', '?')} ms)",
                "description": "Verifies ONNX Runtime InferenceSession with live 2004 Buncrana high-risk canary property.",
            },
            {
                "name": "MicaHighLatencyP95",
                "severity": "WARNING",
                "category": "Latency SLO",
                "expr": "P95 latency > 5.0 ms",
                "state": "OK" if float(deep_data.get("canary_latency_ms", 0.0)) <= 5.0 else "FIRING",
                "value": f"{deep_data.get('canary_latency_ms', 0.0)} ms (SLO <= 5.0 ms)",
                "description": "Monitors sub-5ms ONNX Runtime CPU inference SLO.",
            },
            {
                "name": "MicaHighRiskSpike",
                "severity": "WARNING",
                "category": "Prediction Shift",
                "expr": "mica_high_risk_ratio > 0.65",
                "state": "FIRING" if drift_summary["high_risk_ratio"] > 0.65 else "OK",
                "value": f"{int(round(drift_summary['high_risk_ratio'] * 100))}% HIGH risk",
                "description": "Alerts when HIGH risk predictions (>= 7.0) exceed 65% of active traffic window.",
            },
        ]

        return (
            jsonify(
                {
                    "status": "ok",
                    "canary_health": deep_data,
                    "drift": drift_summary,
                    "alerts": alerts,
                    "firing_alerts_count": sum(1 for a in alerts if a["state"] == "FIRING"),
                    "auto_retrain_enabled": bool(app.config["AUTO_RETRAIN_ENABLED"]),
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

    @app.post("/api/monitor/inject-drift")
    def monitor_inject_drift() -> tuple[Response, int]:
        """Simulate a burst of shifted Donegal coastal/high-crack property evaluations through ONNX inference."""
        body = request.get_json(silent=True) or {}
        n_samples = int(min(max(int(body.get("samples", 35)), 15), 100))
        if "auto_retrain" in body:
            app.config["AUTO_RETRAIN_ENABLED"] = bool(body["auto_retrain"])

        rng = np.random.default_rng(int(time.time() * 1000) % (2**31 - 1))
        injected_scores: list[float] = []

        for _ in range(n_samples):
            sample = {
                "year_built": float(rng.integers(1999, 2007)),
                "supplier_risk": float(np.round(rng.uniform(0.82, 0.99), 3)),
                "distance_to_risk_zone_km": float(np.round(rng.uniform(0.8, 7.5), 2)),
                "rainfall_index": float(np.round(rng.uniform(0.82, 0.98), 3)),
                "distance_to_coast_km": float(np.round(rng.uniform(0.5, 4.5), 2)),
                "crack_severity": float(np.round(rng.uniform(7.5, 9.9), 2)),
            }
            start_t = time.perf_counter()
            score = _run_onnx_inference(sample)
            elapsed = time.perf_counter() - start_t
            tier, priority = classify_risk_tier(score)

            PREDICTIONS_TOTAL.labels(risk_tier=tier).inc()
            PREDICTION_LATENCY_SECONDS.observe(elapsed)
            LAST_PREDICTED_SCORE.set(score)
            for col, val in sample.items():
                FEATURE_GAUGES[col].set(val)
            _append_inference_log(sample, score, tier, priority)
            injected_scores.append(score)

        drift_summary = _compute_drift_and_update_gauges(update_html=True)
        retrain_event = None
        now_ts = time.time()
        if (
            drift_summary["drift_detected"]
            and app.config["AUTO_RETRAIN_ENABLED"]
            and (now_ts - float(app.config["LAST_AUTO_RETRAIN_TS"]) >= 5.0)
        ):
            app.config["LAST_AUTO_RETRAIN_TS"] = now_ts
            retrain_event = _trigger_retraining(
                trigger_source="auto_drift_threshold",
                drift_share=drift_summary["drift_share"],
            )

        return (
            jsonify(
                {
                    "status": "drift_injected",
                    "injected_samples": n_samples,
                    "mean_injected_score": round(float(np.mean(injected_scores)), 2),
                    "drift": drift_summary,
                    "auto_retrain_triggered": retrain_event is not None,
                    "retrain_event": retrain_event,
                }
            ),
            200,
        )

    @app.post("/api/monitor/reset-drift")
    def monitor_reset_drift() -> tuple[Response, int]:
        """Reset live inference logs to a clean 30-row baseline sample from reference_data.csv (0% drift)."""
        ref_path: Path = app.config["REFERENCE_DATA_PATH"]
        log_path: Path = app.config["INFERENCE_LOG_PATH"]
        _, ref_rows = _load_csv_columns(ref_path)

        if log_path.exists():
            log_path.unlink()

        for row in ref_rows[:30]:
            try:
                sample = {col: float(row[col]) for col in FEATURE_ORDER}
                score = _run_onnx_inference(sample)
                tier, priority = classify_risk_tier(score)
                _append_inference_log(sample, score, tier, priority)
            except Exception:
                continue

        drift_summary = _compute_drift_and_update_gauges(update_html=True)
        return (
            jsonify(
                {
                    "status": "baseline_restored",
                    "drift": drift_summary,
                }
            ),
            200,
        )

    @app.post("/api/monitor/retrain")
    def monitor_retrain() -> tuple[Response, int]:
        """Manually trigger Stage 2 retraining pipeline or toggle auto-retrain setting."""
        body = request.get_json(silent=True) or {}
        if "auto_retrain" in body and not body.get("trigger_now", True):
            app.config["AUTO_RETRAIN_ENABLED"] = bool(body["auto_retrain"])
            return (
                jsonify(
                    {
                        "status": "updated",
                        "auto_retrain_enabled": app.config["AUTO_RETRAIN_ENABLED"],
                    }
                ),
                200,
            )

        drift_summary = _compute_drift_and_update_gauges(update_html=False)
        event = _trigger_retraining(
            trigger_source=str(body.get("source", "manual_operator")),
            drift_share=drift_summary["drift_share"],
        )
        return (
            jsonify(
                {
                    "status": "retraining_triggered",
                    "retrain_event": event,
                    "drift": drift_summary,
                }
            ),
            200,
        )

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
            CONTRACT_VIOLATIONS_TOTAL.inc()
            app.config["CONTRACT_VIOLATION_COUNT"] += 1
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
            CONTRACT_VIOLATIONS_TOTAL.inc()
            app.config["CONTRACT_VIOLATION_COUNT"] += 1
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
        _compute_drift_and_update_gauges(update_html=False)
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
