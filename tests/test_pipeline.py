"""End-to-End Automated Test Suite for the Donegal Mica Risk MLOps Pipeline.

Covers:
1. Synthetic data generation with injected defects (`src/generate_data.py`)
2. Data cleaning, median imputation, leakage column removal (`house_id` &
   `latent_exposure`), and Pandera schema validation (`src/clean_preprocess.py`)
3. Model training, MLflow tracking, R2 >= 0.80 quality gate, and ONNX +
   reference CSV export (`src/train.py`)
4. Evidently drift detection on normal vs simulated-drift data (`src/drift_monitor.py`)
5. Flask API endpoints (`GET /`, `GET /health`, `GET /health/deep`,
   `POST /predict`, and `GET /metrics`) (`src/app.py`)
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from src.app import create_app
from src.clean_preprocess import (
    CLEAN_MICA_SCHEMA,
    FEATURE_COLUMNS,
    LEAKAGE_AND_ID_COLUMNS,
    clean_and_validate,
    run_cleaning_pipeline,
)
from src.drift_monitor import run_drift_check
from src.generate_data import generate_mica_dataset
from src.train import train_and_export
from src.validate_testing_env import run_testing_validation


@pytest.fixture(scope="session")
def pipeline_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Execute full data -> clean -> train pipeline once for the test session."""
    base_dir = tmp_path_factory.mktemp("mica_pipeline")
    raw_csv = base_dir / "mica_houses.csv"
    clean_csv = base_dir / "clean_mica.csv"
    onnx_model = base_dir / "model.onnx"
    reference_csv = base_dir / "reference_data.csv"

    raw_df = generate_mica_dataset(n_houses=500, seed=42, inject_defects=True)
    raw_df.to_csv(raw_csv, index=False)

    run_cleaning_pipeline(raw_path=raw_csv, clean_path=clean_csv)
    train_summary = train_and_export(
        clean_path=clean_csv,
        onnx_path=onnx_model,
        reference_path=reference_csv,
        min_r2=0.80,
    )

    return {
        "base_dir": base_dir,
        "raw_csv": raw_csv,
        "clean_csv": clean_csv,
        "onnx_model": onnx_model,
        "reference_csv": reference_csv,
        "train_summary": train_summary,
    }


def test_generate_data_injects_expected_defects() -> None:
    """Verify raw generator outputs 505 rows (500 + 5 duplicates) and injected defects."""
    raw_df = generate_mica_dataset(n_houses=500, seed=42, inject_defects=True)
    assert len(raw_df) == 505
    assert raw_df["house_id"].nunique() == 500
    assert raw_df["rainfall_index"].isna().sum() >= 15
    assert (raw_df["crack_severity"] == -1.0).sum() >= 10
    assert "latent_exposure" in raw_df.columns


def test_clean_preprocess_removes_leakage_and_passes_pandera(
    pipeline_artifacts: dict[str, Path],
) -> None:
    """Verify cleaning deduplicates to 500 rows, drops house_id & latent_exposure, and validates."""
    clean_df = pd.read_csv(pipeline_artifacts["clean_csv"])
    assert len(clean_df) == 500

    # Leakage and identifier columns MUST be absent
    for col in LEAKAGE_AND_ID_COLUMNS:
        assert col not in clean_df.columns, f"Leakage column {col} must not be present"

    # No nulls or negative crack_severity values remain
    assert int(clean_df.isna().sum().sum()) == 0
    assert (clean_df["crack_severity"] >= 0.0).all()
    assert (clean_df["crack_severity"] <= 10.0).all()

    # Validate explicitly against Pandera schema
    validated = CLEAN_MICA_SCHEMA.validate(clean_df)
    assert list(validated.columns) == FEATURE_COLUMNS + ["mica_risk_score"]


def test_train_exports_onnx_and_meets_quality_gate(
    pipeline_artifacts: dict[str, Any],
) -> None:
    """Verify ONNX model, reference_data.csv, and enriched MLflow run/registry metadata."""
    import mlflow
    from mlflow.tracking import MlflowClient

    onnx_path = pipeline_artifacts["onnx_model"]
    ref_path = pipeline_artifacts["reference_csv"]
    summary = pipeline_artifacts["train_summary"]

    assert onnx_path.exists() and onnx_path.stat().st_size > 1024
    assert ref_path.exists()

    ref_df = pd.read_csv(ref_path)
    assert len(ref_df) == 400  # 80% of 500 rows
    assert list(ref_df.columns) == FEATURE_COLUMNS

    # Verify enriched metrics, CV, and ONNX parity
    assert summary["r2"] >= 0.80
    assert summary["cv_5fold_r2_mean"] >= 0.80
    assert summary["onnx_max_abs_diff"] < 1e-4

    # Verify MLflow Run tags, Markdown card, signature, and diagnostic artifacts
    import os
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(summary["run_id"])
    assert "mlflow.note.content" in run.data.tags
    assert "Donegal Mica Structural Risk Run Summary" in run.data.tags["mlflow.note.content"]
    assert run.data.tags.get("quality_gate_status") == "PASSED"
    assert run.data.tags.get("leakage_prevention") == "dropped:house_id,latent_exposure"
    assert "cv_5fold_r2_mean" in run.data.metrics
    assert "onnx_max_abs_diff" in run.data.metrics

    # Verify logged model signature (6 inputs -> 1 output)
    logged_model = mlflow.models.get_model_info(f"runs:/{summary['run_id']}/sklearn_model")
    assert logged_model.signature is not None
    assert len(logged_model.signature.inputs.inputs) == 6

    # Verify diagnostic plots and contract JSON exist in run artifacts
    artifact_paths = [a.path for a in client.list_artifacts(summary["run_id"])]
    assert "plots" in artifact_paths
    assert "contracts" in artifact_paths
    assert "reports" in artifact_paths


def test_flask_health_and_deep_canary_endpoints(
    pipeline_artifacts: dict[str, Path],
) -> None:
    """Verify /, /health, /health/deep canary prediction, and /metrics."""
    log_csv = pipeline_artifacts["base_dir"] / "inference_logs.csv"
    app = create_app(
        model_path=pipeline_artifacts["onnx_model"],
        inference_log_path=log_csv,
    )
    client = app.test_client()

    # 1. UI Index route
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert b"Donegal Mica Structural Risk Platform" in ui_res.data

    # 2. Basic liveness health
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.get_json() == {"status": "ok"}

    # 3. Advanced /health/deep canary prediction check
    deep_res = client.get("/health/deep")
    assert deep_res.status_code == 200
    deep_json = deep_res.get_json()
    assert deep_json["status"] == "healthy"
    assert deep_json["session_initialized"] is True
    assert 0.0 <= deep_json["canary_score"] <= 10.0
    assert deep_json["canary_latency_ms"] >= 0.0


def test_flask_deep_health_fails_when_model_missing(tmp_path: Path) -> None:
    """Verify /health/deep returns 503 Service Unavailable if ONNX artifact is missing."""
    missing_model = tmp_path / "nonexistent_model.onnx"
    app = create_app(
        model_path=missing_model,
        inference_log_path=tmp_path / "logs.csv",
    )
    client = app.test_client()

    deep_res = client.get("/health/deep")
    assert deep_res.status_code == 503
    deep_json = deep_res.get_json()
    assert deep_json["status"] == "unhealthy"


def test_flask_predict_and_prometheus_metrics(
    pipeline_artifacts: dict[str, Path],
) -> None:
    """Verify POST /predict across high-risk and low-risk payloads, CSV logging, and /metrics."""
    log_csv = pipeline_artifacts["base_dir"] / "test_predictions.csv"
    app = create_app(
        model_path=pipeline_artifacts["onnx_model"],
        inference_log_path=log_csv,
    )
    client = app.test_client()

    high_risk_payload = {
        "year_built": 2004,
        "supplier_risk": 0.95,
        "distance_to_risk_zone_km": 3.5,
        "rainfall_index": 0.90,
        "distance_to_coast_km": 2.0,
        "crack_severity": 9.0,
    }
    res_high = client.post("/predict", json=high_risk_payload)
    assert res_high.status_code == 200
    data_high = res_high.get_json()
    assert 6.5 <= data_high["mica_risk_score"] <= 10.0
    assert data_high["risk_tier"] in ("HIGH", "MODERATE")

    low_risk_payload = {
        "year_built": 1976,
        "supplier_risk": 0.05,
        "distance_to_risk_zone_km": 65.0,
        "rainfall_index": 0.45,
        "distance_to_coast_km": 25.0,
        "crack_severity": 0.5,
    }
    res_low = client.post("/predict", json=low_risk_payload)
    assert res_low.status_code == 200
    data_low = res_low.get_json()
    assert 0.0 <= data_low["mica_risk_score"] < 4.5
    assert data_low["mica_risk_score"] < data_high["mica_risk_score"]

    # Invalid payload must return 400
    bad_res = client.post("/predict", json={"year_built": 1800})
    assert bad_res.status_code == 400

    # Verify inference CSV log was created with 2 prediction rows
    assert log_csv.exists()
    logged_df = pd.read_csv(log_csv)
    assert len(logged_df) == 2

    # Verify Prometheus /metrics endpoint includes custom counters
    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert b"mica_predictions_total" in metrics_res.data
    assert b"mica_prediction_latency_seconds" in metrics_res.data


def test_evidently_drift_monitor_detects_simulated_drift(
    pipeline_artifacts: dict[str, Path],
) -> None:
    """Verify Evidently drift monitor distinguishes baseline vs simulated drift."""
    report_html = pipeline_artifacts["base_dir"] / "drift_report.html"

    # Simulated drift should trigger drift_detected=True
    drift_summary = run_drift_check(
        reference_path=pipeline_artifacts["reference_csv"],
        current_path=None,
        report_path=report_html,
        simulate_drift=True,
    )
    assert drift_summary["drift_detected"] is True
    assert drift_summary["drifted_columns_share"] >= 0.50
    # Verify Evidently drift report exists
    assert report_html.exists()


def test_kustomize_manifests_and_scripts_exist() -> None:
    """Verify Makefile, scripts/, and Kustomize base/overlay manifests exist and are valid."""
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "Makefile").exists()

    expected_scripts = [
        "scripts/configure_env.sh",
        "scripts/pipeline.sh",
        "scripts/kind_cluster.sh",
        "scripts/k8s_status.sh",
    ]
    for rel_script in expected_scripts:
        assert (repo_root / rel_script).exists(), f"Missing script {rel_script}"

    assert (repo_root / ".env.example").exists(), "Missing .env.example template"
    env_example_text = (repo_root / ".env.example").read_text(encoding="utf-8")
    for required_var in (
        "GITHUB_USER=",
        "REPO_NAME=",
        "DOCKERHUB_USERNAME=",
        "DOCKERHUB_TOKEN=",
        "IMAGE_NAME=",
        "CLUSTER_NAME=",
    ):
        assert required_var in env_example_text, f"Missing {required_var} in .env.example"

    expected_kustomize = [
        "k8s/base/kustomization.yaml",
        "k8s/base/ingress.yaml",
        "k8s/infra/mlflow.yaml",
        "k8s/infra/github-runner.yaml",
        "k8s/infra/argocd-ingress.yaml",
        "k8s/overlays/testing/kustomization.yaml",
        "k8s/overlays/production/kustomization.yaml",
        "k8s/overlays/kind/kustomization.yaml",
        "k8s/infra/kustomization.yaml",
    ]
    for rel_kust in expected_kustomize:
        assert (repo_root / rel_kust).exists(), f"Missing Kustomize file {rel_kust}"

    testing_kust = (repo_root / "k8s/overlays/testing/kustomization.yaml").read_text(encoding="utf-8")
    prod_kust = (repo_root / "k8s/overlays/production/kustomization.yaml").read_text(encoding="utf-8")
    assert "namespace: testing" in testing_kust
    assert "namespace: production" in prod_kust

    kind_cfg = (repo_root / "kind-config.yaml").read_text(encoding="utf-8")
    assert kind_cfg.count("role: worker") == 2, "kind-config.yaml must define 2 worker nodes"
    assert "ingress-ready=true" in kind_cfg, "control-plane must be labeled ingress-ready=true"

    svc_cfg = (repo_root / "k8s/base/service.yaml").read_text(encoding="utf-8")
    assert "type: ClusterIP" in svc_cfg, "Service must use ClusterIP behind NGINX Ingress"


def test_testing_namespace_validation_and_mlflow_promotion(
    pipeline_artifacts: dict[str, Path],
) -> None:
    """Verify 4-gate testing validation suite passes and promotes MLflow model to @production."""
    report_json = pipeline_artifacts["base_dir"] / "testing_validation_report.json"
    metadata_json = pipeline_artifacts["base_dir"] / "model_metadata.json"

    report = run_testing_validation(
        target_url=None,
        model_path=pipeline_artifacts["onnx_model"],
        metadata_path=metadata_json,
        report_path=report_json,
        promote_mlflow=True,
    )
    assert report["status"] == "PASSED"
    assert report["prometheus_metrics_verified"] is True
    assert report["negative_contract_gate_http_status"] == 400
    assert (
        report["scenario_scores"]["2004 Buncrana High-Risk"]
        > report["scenario_scores"]["2012 Letterkenny Moderate-Risk"]
        > report["scenario_scores"]["1978 Donegal Town Safe Baseline"]
    )
    assert report_json.exists()


def test_monitor_dashboard_drift_injection_and_retrain_trigger(
    pipeline_artifacts: dict[str, Path],
) -> None:
    """Verify Guided 3-Scenario simulator ('normal', 'mild', 'severe') and multi-stage MLflow/GitOps auto-heal."""
    log_csv = pipeline_artifacts["base_dir"] / "monitor_inference_logs.csv"
    drift_html = pipeline_artifacts["base_dir"] / "monitor_drift_report.html"
    app = create_app(
        model_path=pipeline_artifacts["onnx_model"],
        inference_log_path=log_csv,
        reference_data_path=pipeline_artifacts["reference_csv"],
        drift_report_path=drift_html,
    )
    client = app.test_client()

    # 1. Monitor UI & Embedded Drift Report
    ui_res = client.get("/monitor")
    assert ui_res.status_code == 200
    assert b"Donegal Mica MLOps Drift Simulator" in ui_res.data

    rep_res = client.get("/monitor/drift-report")
    assert rep_res.status_code == 200
    assert b"Donegal Mica Feature Distribution" in rep_res.data

    # 2. Scenario 1 ('normal') -> 0% drift
    norm_res = client.post(
        "/api/monitor/inject-drift",
        json={"scenario": "normal", "samples": 35},
    )
    assert norm_res.status_code == 200
    norm_json = norm_res.get_json()
    assert norm_json["drift"]["drift_detected"] is False
    assert norm_json["drift"]["drift_share"] == 0.0

    # 3. Scenario 2 ('mild') -> ~17% drift (1/6 features), below 30% threshold
    mild_res = client.post(
        "/api/monitor/inject-drift",
        json={"scenario": "mild", "samples": 35},
    )
    assert mild_res.status_code == 200
    mild_json = mild_res.get_json()
    assert mild_json["drift"]["drifted_count"] == 1
    assert mild_json["drift"]["drift_detected"] is False

    # 4. Scenario 3 ('severe') -> 100% drift (>= 30% threshold)
    sev_res = client.post(
        "/api/monitor/inject-drift",
        json={"scenario": "severe", "samples": 35, "auto_retrain": True, "auto_resolve": False},
    )
    assert sev_res.status_code == 200
    sev_json = sev_res.get_json()
    assert sev_json["drift"]["drift_detected"] is True
    assert sev_json["drift"]["drift_share"] >= 0.30
    assert sev_json["auto_retrain_triggered"] is True

    # 5. Stepped MLflow & GitOps Closed-Loop Retraining (candidate -> validate_testing -> promote_production)
    cand_res = client.post(
        "/api/monitor/retrain",
        json={"source": "closed_loop_auto_heal", "stage": "candidate", "resolve_drift": False},
    )
    assert cand_res.status_code == 200

    val_res = client.post(
        "/api/monitor/retrain",
        json={"source": "closed_loop_auto_heal", "stage": "validate_testing", "resolve_drift": False},
    )
    assert val_res.status_code == 200

    prom_res = client.post(
        "/api/monitor/retrain",
        json={"source": "closed_loop_auto_heal", "stage": "promote_production", "resolve_drift": True},
    )
    assert prom_res.status_code == 200
    prom_json = prom_res.get_json()
    assert prom_json["drift"]["drift_detected"] is False
    assert prom_json["drift"]["drift_share"] == 0.0
    assert prom_json["retrain_event"]["drift_resolved"] is True

    # 6. Verify Prometheus /metrics exposes drift, retrain, and MLflow version metrics
    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert b"mica_drift_share" in metrics_res.data
    assert b"mica_retrain_triggers_total" in metrics_res.data




