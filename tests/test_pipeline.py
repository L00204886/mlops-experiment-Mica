# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Core MLOps Pipeline Test Suite (`tests/test_pipeline.py`).

Purpose & Context:
    Verifies all 4 core MLOps stages (`generate` -> `clean` -> `train/ONNX` -> `Flask API`
    -> `Evidently drift`) in a single isolated pytest session.

Why It Exists:
    Enforces end-to-end contract parity without hardcoding counts/thresholds and without
    touching `./mlruns` or the live Kubernetes MLflow Registry (`tmp_path_factory` isolation).

Inputs, Outputs & Dependencies:
    - Inputs: `.env.example`, `.env`, caller env overrides (`DATA_ROWS`, `RANDOM_SEED`,
      `MIN_R2`, `DRIFT_THRESHOLD`).
    - Outputs: 4 pytest assertions verifying data integrity, R²/ONNX parity, Flask API/logs
      isolation, and drift report generation.
    - Dependencies: `pytest`, `pandas`, `src.data.*`, `src.training.train`, `src.inference.app`,
      `src.monitoring.drift_cli`, `src.common.domain`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import pytest

from src.common.domain import CANARY_PAYLOAD, FEATURE_COLUMNS
from src.data.clean import (
    CLEAN_MICA_SCHEMA,
    LEAKAGE_AND_ID_COLUMNS,
    clean_and_validate,
    run_cleaning_pipeline,
)
from src.data.generate import generate_mica_dataset
from src.inference.app import create_app
from src.monitoring.drift_cli import run_drift_check
from src.training.train import train_and_export


# ==============================================================================
# 1. Dynamic Environment Configuration Loader (`.env.example` -> `.env` -> `os.environ`)
# ==============================================================================
def _load_env_config() -> dict[str, Any]:
    """Resolve pipeline test parameters from `.env.example`, `.env`, and process environment.

    Returns:
        Dictionary with typed keys `data_rows`, `seed`, `min_r2`, and `drift_threshold`.
    """
    values: dict[str, str] = {}
    for filename in (".env.example", ".env"):
        env_path = REPO_ROOT / filename
        if env_path.exists():
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if val.strip():
                    values[key.strip()] = val.strip()

    # Caller environment variables (e.g., CI overrides) take highest precedence
    values.update({k: v for k, v in os.environ.items() if v})
    return {
        "data_rows": int(values["DATA_ROWS"]),
        "seed": int(values["RANDOM_SEED"]),
        "min_r2": float(values["MIN_R2"]),
        "drift_threshold": float(values["DRIFT_THRESHOLD"]),
    }


ENV_CFG = _load_env_config()


# ==============================================================================
# 2. Session-Scoped Pipeline Fixture (Isolated in Temporary Directory)
# ==============================================================================
@pytest.fixture(scope="session")
def pipeline_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Execute Stage 1 (Generate + Clean) and Stage 2 (Train + ONNX Export) once per session.

    Temporarily redirects `MLFLOW_TRACKING_URI` into `tmp_path_factory` (and restores it
    in `finally`) so unit tests stay 100% hermetic.

    Args:
        tmp_path_factory: Pytest built-in session temporary directory fixture.

    Returns:
        Dictionary of artifact `Path`s and Stage 2 `train_summary` metrics.
    """
    base_dir = tmp_path_factory.mktemp("mica_pipeline")
    raw_csv = base_dir / "mica_houses.csv"
    clean_csv = base_dir / "clean_mica.csv"
    onnx_model = base_dir / "model.onnx"
    reference_csv = base_dir / "reference_data.csv"

    # Isolate MLflow file store inside tmp_path so tests have zero side effects
    prev_uri = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = str(base_dir / "mlruns")
    try:
        raw_df = generate_mica_dataset(
            n_houses=ENV_CFG["data_rows"],
            seed=ENV_CFG["seed"],
            inject_defects=True,
        )
        raw_df.to_csv(raw_csv, index=False)
        run_cleaning_pipeline(raw_path=raw_csv, clean_path=clean_csv)
        train_summary = train_and_export(
            clean_path=clean_csv,
            onnx_path=onnx_model,
            reference_path=reference_csv,
            min_r2=ENV_CFG["min_r2"],
            random_state=ENV_CFG["seed"],
        )
    finally:
        if prev_uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = prev_uri

    return {
        "base_dir": base_dir,
        "raw_csv": raw_csv,
        "clean_csv": clean_csv,
        "onnx_model": onnx_model,
        "reference_csv": reference_csv,
        "train_summary": train_summary,
    }


# ==============================================================================
# 3. Four Core MLOps Stage Tests
# ==============================================================================
def test_data_generation_and_cleaning(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 1: Verify cleaned CSV row count, leakage column stripping, Pandera contract, and live augmentation.

    Args:
        pipeline_artifacts: Session fixture providing Stage 1/2 output paths.
    """
    assert pipeline_artifacts["raw_csv"].exists()
    assert pipeline_artifacts["clean_csv"].exists()

    clean_df = pd.read_csv(pipeline_artifacts["clean_csv"])
    assert len(clean_df) == ENV_CFG["data_rows"]
    for col in LEAKAGE_AND_ID_COLUMNS:
        assert col not in clean_df.columns
    CLEAN_MICA_SCHEMA.validate(clean_df)

    # Verify live harvested `/predict` feature rows preserve observed X verbatim and pass Pandera cleaning
    augmented_raw = generate_mica_dataset(
        n_houses=ENV_CFG["data_rows"],
        seed=ENV_CFG["seed"],
        inject_defects=True,
        live_feature_rows=[{"timestamp_utc": "2026-12-05T21:00:00+00:00", **CANARY_PAYLOAD}],
    )
    augmented_clean = clean_and_validate(augmented_raw)
    assert len(augmented_clean) == ENV_CFG["data_rows"] + 1
    last_row = augmented_clean.iloc[-1]
    for col, expected_val in CANARY_PAYLOAD.items():
        assert float(last_row[col]) == pytest.approx(float(expected_val), abs=1e-2)


def test_model_training_and_onnx_export(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 2: Verify holdout `R2 >= MIN_R2`, ONNX numerical parity (`< 1e-4`), and baseline schema.

    Args:
        pipeline_artifacts: Session fixture providing Stage 1/2 artifacts and training summary.
    """
    summary = pipeline_artifacts["train_summary"]
    assert pipeline_artifacts["onnx_model"].exists()
    assert pipeline_artifacts["reference_csv"].exists()
    assert summary["r2"] >= ENV_CFG["min_r2"]
    assert summary["onnx_max_abs_diff"] < 1e-4

    ref_df = pd.read_csv(pipeline_artifacts["reference_csv"])
    assert list(ref_df.columns) == FEATURE_COLUMNS


def test_flask_api_inference_and_health(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 3: Verify `/health/deep`, synthetic UI log isolation, `/logs/recent`, HTTP 400, and `/metrics`.

    Args:
        pipeline_artifacts: Session fixture providing ONNX model and reference CSV.
    """
    app = create_app(
        model_path=pipeline_artifacts["onnx_model"],
        inference_log_path=pipeline_artifacts["base_dir"] / "inference_logs.csv",
        reference_data_path=pipeline_artifacts["reference_csv"],
    )
    client = app.test_client()

    # Readiness canary check
    deep_res = client.get("/health/deep")
    assert deep_res.status_code == 200
    assert deep_res.get_json()["status"] == "healthy"

    # Synthetic UI preset click returns 200 OK without polluting drift CSV logs
    log_csv = pipeline_artifacts["base_dir"] / "inference_logs.csv"
    preset_res = client.post(
        "/predict", json=CANARY_PAYLOAD, headers={"X-Traffic-Source": "ui-preset"}
    )
    assert preset_res.status_code == 200
    assert preset_res.get_json()["drift_logged"] is False
    assert not log_csv.exists()

    # Organic inference request logs normally vs. out-of-bounds contract rejection
    pred_res = client.post("/predict", json=CANARY_PAYLOAD)
    assert pred_res.status_code == 200
    assert pred_res.get_json()["drift_logged"] is True
    assert 0.0 <= pred_res.get_json()["mica_risk_score"] <= 10.0
    assert log_csv.exists() and len(pd.read_csv(log_csv)) == 1

    # `/logs/recent` exports only organic feature vectors (stripping y_hat predictions)
    logs_res = client.get("/logs/recent?limit=50")
    assert logs_res.status_code == 200
    logs_payload = logs_res.get_json()
    assert logs_payload["count"] == 1
    exported_row = logs_payload["rows"][0]
    for col in FEATURE_COLUMNS:
        assert col in exported_row
    assert "mica_risk_score" not in exported_row
    assert "risk_tier" not in exported_row

    bad_res = client.post("/predict", json={"year_built": 1800})
    assert bad_res.status_code == 400

    # Prometheus scrape endpoint
    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    for expected_metric in (
        b"mica_predictions_total",
        b"mica_drift_window_samples",
        b"mica_drift_sample_gate_ready",
        b"mica_feature_reference_mean",
        b"mica_feature_current_mean",
        b"mica_feature_ks_pvalue",
        b"mica_canary_latency_seconds",
        b"mica_build_info",
    ):
        assert expected_metric in metrics_res.data


def test_drift_detection(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 4: Verify Evidently detects synthetic coastal drift above `DRIFT_THRESHOLD` and writes HTML.

    Args:
        pipeline_artifacts: Session fixture providing reference training CSV.
    """
    report_html = pipeline_artifacts["base_dir"] / "drift_report.html"
    drift_summary = run_drift_check(
        reference_path=pipeline_artifacts["reference_csv"],
        current_path=None,
        report_path=report_html,
        simulate_drift=True,
        drift_share_threshold=ENV_CFG["drift_threshold"],
    )
    assert drift_summary["drift_detected"] is True
    assert drift_summary["drifted_columns_share"] >= ENV_CFG["drift_threshold"]
    assert report_html.exists()
