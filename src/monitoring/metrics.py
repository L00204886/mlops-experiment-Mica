# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Prometheus Telemetry & Kolmogorov-Smirnov Drift Evaluator (`src/monitoring/metrics.py`).

Responsibilities:
- Defines all Prometheus `Counter`, `Histogram`, and `Gauge` collectors
- Implements lightweight NumPy two-sample Kolmogorov-Smirnov drift math (so runtime
  containers do not need `scipy`, `pandas`, or `evidently` installed)
- Exposes the `GET /metrics` Flask Blueprint scraped by Prometheus
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Callable

from flask import Blueprint, Response
import numpy as np
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.common.domain import FEATURE_ORDER, detect_major_minor


DEFAULT_DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", "0.30"))
DEFAULT_DRIFT_WINDOW_SIZE = int(os.environ.get("DRIFT_WINDOW_SIZE", "300"))
DEFAULT_DRIFT_MIN_SAMPLES = int(os.environ.get("DRIFT_MIN_SAMPLES", "100"))
DEFAULT_DRIFT_LOOKBACK_DAYS = int(os.environ.get("DRIFT_LOOKBACK_DAYS", "30"))


# ==============================================================================
# 1. Prometheus Collectors (Inference Latency, Tier Distribution & Drift Gauges)
# ==============================================================================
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
DRIFT_SHARE_GAUGE = Gauge(
    "mica_drift_share",
    "Share of Donegal Mica input features currently exhibiting statistical drift (0.0 to 1.0)",
)
MODEL_ALIGNMENT_GAUGE = Gauge(
    "mica_model_alignment_status",
    "1 if pod baked model provenance matches MLflow registry and K8s release tag, else 0",
)
DRIFT_WINDOW_SAMPLES_GAUGE = Gauge(
    "mica_drift_window_samples",
    "Active rolling prediction count inside the 30-day drift window (0 to window_size)",
)
DRIFT_SAMPLE_GATE_READY_GAUGE = Gauge(
    "mica_drift_sample_gate_ready",
    "1 if logged predictions >= min_samples required to evaluate statistical drift, else 0",
)
CANARY_LATENCY_GAUGE = Gauge(
    "mica_canary_latency_seconds",
    "Execution latency of the /health/deep ONNX canary readiness check in seconds",
)
BUILD_INFO_GAUGE = Gauge(
    "mica_build_info",
    "Baked ONNX model and container release provenance metadata",
    ["semver", "registry_semver", "release_tag", "mlflow_alias", "onnx_sha256"],
)
FEATURE_DRIFT_GAUGE = Gauge(
    "mica_feature_drift_score",
    "Two-sample Kolmogorov-Smirnov drift statistic D (0.0 to 1.0) per feature",
    ["feature"],
)
FEATURE_REF_MEAN_GAUGE = Gauge(
    "mica_feature_reference_mean",
    "Reference training baseline mean per Donegal Mica input feature",
    ["feature"],
)
FEATURE_CUR_MEAN_GAUGE = Gauge(
    "mica_feature_current_mean",
    "Current rolling window mean per Donegal Mica input feature",
    ["feature"],
)
FEATURE_KS_PVALUE_GAUGE = Gauge(
    "mica_feature_ks_pvalue",
    "Two-sample Kolmogorov-Smirnov p-value (0.0 to 1.0) per feature",
    ["feature"],
)


def set_build_info_gauge(
    semver: str,
    release_tag: str,
    mlflow_alias: str,
    onnx_sha256: str,
    registry_semver: str = "",
) -> None:
    """Publish single active `mica_build_info` label set (clearing stale label combinations)."""
    eff_semver = semver or f"v{detect_major_minor()}.1"
    BUILD_INFO_GAUGE.clear()
    BUILD_INFO_GAUGE.labels(
        semver=eff_semver,
        registry_semver=registry_semver or eff_semver,
        release_tag=release_tag or "local",
        mlflow_alias=mlflow_alias or "production",
        onnx_sha256=(onnx_sha256[:12] if onnx_sha256 else "unknown"),
    ).set(1.0)

# Pre-initialize labeled counters to 0.0 at pod startup so fresh pods emit explicit `0`
# series instead of `null` (preventing Grafana from falling back to terminated pod history).
for _tier in ("LOW", "MODERATE", "HIGH"):
    PREDICTIONS_TOTAL.labels(risk_tier=_tier)


# ==============================================================================
# 2. Pure-NumPy Kolmogorov-Smirnov Drift Evaluation & SHA-256 Helpers
# ==============================================================================
def two_sample_ks_statistic(
    ref_vals: np.ndarray, cur_vals: np.ndarray
) -> tuple[float, float]:
    """Compute exact two-sample Kolmogorov-Smirnov statistic D and asymptotic p-value.

    Evaluates empirical CDFs via `np.searchsorted` (`D = max |F_ref(x) - F_cur(x)|`) and
    Smirnov's alternating exponential series so runtime pods need only `numpy` (no `scipy`).
    """
    r = np.sort(np.asarray(ref_vals, dtype=np.float64))
    c = np.sort(np.asarray(cur_vals, dtype=np.float64))
    n1, n2 = len(r), len(c)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    # Empirical CDF supremum distance D across the combined support
    all_vals = np.concatenate([r, c])
    cdf1 = np.searchsorted(r, all_vals, side="right") / float(n1)
    cdf2 = np.searchsorted(c, all_vals, side="right") / float(n2)
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))

    # Stephens-adjusted Smirnov asymptotic p-value approximation
    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam <= 0.0:
        return d_stat, 1.0
    p_val = sum(
        ((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2)) for k in range(1, 25)
    )
    return round(d_stat, 4), round(float(np.clip(2.0 * p_val, 0.0, 1.0)), 6)


def load_csv_columns(
    csv_path: Path,
    lookback_days: int | None = None,
) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Read feature arrays and raw rows from CSV using stdlib `csv.DictReader`, optionally filtering by age."""
    cols: dict[str, list[float]] = {c: [] for c in FEATURE_ORDER}
    rows: list[dict[str, Any]] = []
    if not csv_path.exists():
        return cols, rows
    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=lookback_days)
        if lookback_days and lookback_days > 0
        else None
    )
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if cutoff is not None and row.get("timestamp_utc"):
                try:
                    ts = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if ts < cutoff:
                        continue
                except ValueError:
                    pass
            rows.append(row)
            for c in FEATURE_ORDER:
                if c in row and row[c] not in ("", None):
                    try:
                        cols[c].append(float(row[c]))
                    except ValueError:
                        pass
    return cols, rows


def compute_onnx_sha256(onnx_path: Path) -> str:
    """Compute SHA-256 hash of the baked ONNX model binary for provenance checks."""
    if not onnx_path.exists():
        return ""
    h = hashlib.sha256()
    with onnx_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_live_drift_gauges(
    reference_path: Path,
    inference_log_path: Path,
    window_size: int | None = None,
    min_samples: int | None = None,
    lookback_days: int | None = None,
) -> dict[str, Any]:
    """Compare active rolling inference window (`last 30d`, `N=300`, `min>=100`) against `reference_data.csv`."""
    eff_window = window_size if window_size is not None else int(os.environ.get("DRIFT_WINDOW_SIZE", str(DEFAULT_DRIFT_WINDOW_SIZE)))
    eff_min = min_samples if min_samples is not None else int(os.environ.get("DRIFT_MIN_SAMPLES", str(DEFAULT_DRIFT_MIN_SAMPLES)))
    eff_days = lookback_days if lookback_days is not None else int(os.environ.get("DRIFT_LOOKBACK_DAYS", str(DEFAULT_DRIFT_LOOKBACK_DAYS)))

    ref_cols, ref_rows = load_csv_columns(reference_path)
    cur_cols, cur_rows = load_csv_columns(inference_log_path, lookback_days=eff_days)
    # Guardrail 1 (Cold-Start Sample Gate): Suppress drift evaluation until at least
    # `eff_min` (100) organic predictions exist in the 30-day rolling window (`eff_window`=300).
    has_sufficient_logs = len(cur_rows) >= eff_min
    feature_details: dict[str, Any] = {}
    drifted_count = 0

    for col in FEATURE_ORDER:
        r_arr = np.asarray(ref_cols.get(col, []), dtype=np.float64)
        c_list = cur_cols.get(col, [])[-eff_window:] if has_sufficient_logs else []
        c_arr = np.asarray(c_list, dtype=np.float64) if len(c_list) > 0 else r_arr

        if len(r_arr) > 0 and len(c_arr) > 0 and has_sufficient_logs:
            d_stat, p_val = two_sample_ks_statistic(r_arr, c_arr)
            # Guardrail 2 (Dual Threshold): Require both statistical significance (`p < 0.05`)
            # and practical effect size (`D >= 0.25`) to prevent hypersensitivity at N=300.
            is_drifted = bool(p_val < 0.05 and d_stat >= 0.25)
        else:
            d_stat, p_val, is_drifted = 0.0, 1.0, False

        if is_drifted:
            drifted_count += 1
        ref_mean = round(float(np.mean(r_arr)), 3) if len(r_arr) > 0 else 0.0
        cur_mean = round(float(np.mean(c_arr)), 3) if len(c_arr) > 0 else 0.0
        FEATURE_DRIFT_GAUGE.labels(feature=col).set(d_stat)
        FEATURE_REF_MEAN_GAUGE.labels(feature=col).set(ref_mean)
        FEATURE_CUR_MEAN_GAUGE.labels(feature=col).set(cur_mean)
        FEATURE_KS_PVALUE_GAUGE.labels(feature=col).set(p_val)
        feature_details[col] = {
            "ref_mean": ref_mean,
            "cur_mean": cur_mean,
            "ks_statistic": d_stat,
            "p_value": p_val,
            "drifted": is_drifted,
        }

    # Guardrail 3 (Dataset Drift Gate): Flag dataset drift when >= 30% (>= 2 of 6) features shift;
    # scraped every 2s by Prometheus and evaluated by Grafana's `MicaDataDriftAutoHeal` rule.
    total_features = len(FEATURE_ORDER)
    drift_share = round(drifted_count / float(total_features), 4)
    drift_detected = bool(drift_share >= DEFAULT_DRIFT_THRESHOLD)
    DRIFT_SHARE_GAUGE.set(drift_share)

    recent_rows = cur_rows[-eff_window:]
    DRIFT_WINDOW_SAMPLES_GAUGE.set(float(len(recent_rows)))
    DRIFT_SAMPLE_GATE_READY_GAUGE.set(1.0 if has_sufficient_logs else 0.0)

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "reference_rows": len(ref_rows),
        "current_rows": len(recent_rows),
        "total_logged_predictions": len(cur_rows),
        "window_size": eff_window,
        "min_samples": eff_min,
        "lookback_days": eff_days,
        "sample_gate_ready": has_sufficient_logs,
        "drift_threshold": DEFAULT_DRIFT_THRESHOLD,
        "drifted_count": drifted_count,
        "total_features": total_features,
        "drift_share": drift_share,
        "drift_detected": drift_detected,
        "features": feature_details,
    }


# ==============================================================================
# 3. Prometheus Scrape Blueprint (`GET /metrics`)
# ==============================================================================
def create_metrics_blueprint(
    refresh_drift_fn: Callable[[], Any],
    provenance_fn: Callable[[], Any] | None = None,
) -> Blueprint:
    """Create Flask Blueprint serving `GET /metrics` for Prometheus scraping."""
    bp = Blueprint("monitoring_metrics", __name__)

    @bp.get("/metrics")
    def metrics() -> Response:
        refresh_drift_fn()
        if provenance_fn is not None:
            provenance_fn()
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    return bp
