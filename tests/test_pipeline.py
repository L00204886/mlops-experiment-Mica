"""Core MLOps Pipeline Test Suite (tests/test_pipeline.py).

Verifies the 4 bare-essential MLOps stages using configuration from `.env` / environment:
1. Data Generation & Cleaning (`DATA_ROWS`, leakage removal, Pandera contract)
2. Model Training & ONNX Export (`r2 >= MIN_R2`, `model.onnx` & `reference_data.csv`)
3. Flask ONNX Inference API (`/health/deep`, `/predict` valid & invalid, `/metrics`)
4. Continuous Drift Detection (`DRIFT_THRESHOLD` triggered on shifted distribution)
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

from src.app import create_app
from src.clean_preprocess import (
    CLEAN_MICA_SCHEMA,
    LEAKAGE_AND_ID_COLUMNS,
    run_cleaning_pipeline,
)
from src.domain import CANARY_PAYLOAD, FEATURE_COLUMNS
from src.drift_monitor import run_drift_check
from src.generate_data import generate_mica_dataset
from src.train import train_and_export


def _load_env_config() -> dict[str, Any]:
    """Load test parameters from environment, falling back to .env and .env.example."""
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
    values.update({k: v for k, v in os.environ.items() if v})
    return {
        "data_rows": int(values["DATA_ROWS"]),
        "seed": int(values["RANDOM_SEED"]),
        "min_r2": float(values["MIN_R2"]),
        "drift_threshold": float(values["DRIFT_THRESHOLD"]),
    }


ENV_CFG = _load_env_config()


@pytest.fixture(scope="session")
def pipeline_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run generate -> clean -> train once in an isolated temporary directory."""
    base_dir = tmp_path_factory.mktemp("mica_pipeline")
    raw_csv = base_dir / "mica_houses.csv"
    clean_csv = base_dir / "clean_mica.csv"
    onnx_model = base_dir / "model.onnx"
    reference_csv = base_dir / "reference_data.csv"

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


def test_data_generation_and_cleaning(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 1: Raw CSV is generated and cleaned to DATA_ROWS leakage-free, Pandera-valid rows."""
    assert pipeline_artifacts["raw_csv"].exists()
    assert pipeline_artifacts["clean_csv"].exists()

    clean_df = pd.read_csv(pipeline_artifacts["clean_csv"])
    assert len(clean_df) == ENV_CFG["data_rows"]
    for col in LEAKAGE_AND_ID_COLUMNS:
        assert col not in clean_df.columns
    CLEAN_MICA_SCHEMA.validate(clean_df)


def test_model_training_and_onnx_export(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 2: Model meets MIN_R2 quality gate and exports valid ONNX & reference baseline."""
    summary = pipeline_artifacts["train_summary"]
    assert pipeline_artifacts["onnx_model"].exists()
    assert pipeline_artifacts["reference_csv"].exists()
    assert summary["r2"] >= ENV_CFG["min_r2"]
    assert summary["onnx_max_abs_diff"] < 1e-4

    ref_df = pd.read_csv(pipeline_artifacts["reference_csv"])
    assert list(ref_df.columns) == FEATURE_COLUMNS


def test_flask_api_inference_and_health(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 3: Flask ONNX service serves /health/deep, /predict (valid & 400 invalid), and /metrics."""
    app = create_app(
        model_path=pipeline_artifacts["onnx_model"],
        inference_log_path=pipeline_artifacts["base_dir"] / "inference_logs.csv",
        reference_data_path=pipeline_artifacts["reference_csv"],
    )
    client = app.test_client()

    deep_res = client.get("/health/deep")
    assert deep_res.status_code == 200
    assert deep_res.get_json()["status"] == "healthy"

    pred_res = client.post("/predict", json=CANARY_PAYLOAD)
    assert pred_res.status_code == 200
    assert 0.0 <= pred_res.get_json()["mica_risk_score"] <= 10.0

    bad_res = client.post("/predict", json={"year_built": 1800})
    assert bad_res.status_code == 400

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert b"mica_predictions_total" in metrics_res.data


def test_drift_detection(pipeline_artifacts: dict[str, Any]) -> None:
    """Stage 4: Evidently drift monitor detects shifted distribution above DRIFT_THRESHOLD."""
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
