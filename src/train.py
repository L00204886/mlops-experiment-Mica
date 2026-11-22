"""Stage 2 Model Training, MLflow Lineage Tracking, Quality Gate, and ONNX Export.

Loads `data/processed/clean_mica.csv`, splits 80/20 (`random_state=42`), trains a
`RandomForestRegressor`, logs parameters/metrics/lineage to MLflow, enforces the
`R2 >= 0.80` quality gate, exports the model to `artifacts/model.onnx` via
`skl2onnx`, and writes `X_train` to `artifacts/reference_data.csv` for drift
monitoring.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DEFAULT_CLEAN_PATH = Path("data/processed/clean_mica.csv")
DEFAULT_ONNX_PATH = Path("artifacts/model.onnx")
DEFAULT_REFERENCE_PATH = Path("artifacts/reference_data.csv")

FEATURE_COLUMNS = [
    "year_built",
    "supplier_risk",
    "distance_to_risk_zone_km",
    "rainfall_index",
    "distance_to_coast_km",
    "crack_severity",
]
TARGET_COLUMN = "mica_risk_score"
MIN_R2_QUALITY_GATE = 0.80


def _get_git_sha() -> str:
    """Resolve current Git commit SHA from environment or git CLI."""
    env_sha = os.environ.get("GITHUB_SHA") or os.environ.get("GIT_COMMIT_SHA")
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "local-dev"
    except Exception:
        return "local-dev"


def _compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_and_export(
    clean_path: Path = DEFAULT_CLEAN_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    reference_path: Path = DEFAULT_REFERENCE_PATH,
    min_r2: float = MIN_R2_QUALITY_GATE,
    n_estimators: int = 200,
    max_depth: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train RandomForestRegressor, log to MLflow, enforce R2 gate, and export ONNX + reference CSV."""
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {clean_path}. Run src/clean_preprocess.py first."
        )

    df = pd.read_csv(clean_path)

    # Guard against accidental leakage columns
    for forbidden in ("house_id", "latent_exposure"):
        if forbidden in df.columns:
            raise ValueError(f"Leakage/ID column '{forbidden}' found in cleaned dataset!")

    X = df[FEATURE_COLUMNS].astype(np.float32)
    y = df[TARGET_COLUMN].astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=random_state,
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    dataset_sha = _compute_file_sha256(clean_path)
    git_sha = _get_git_sha()

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("donegal-mica-risk-prediction")

    with mlflow.start_run(run_name=f"rf-onnx-{git_sha[:7]}") as run:
        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": 2,
                "random_state": random_state,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "features": ",".join(FEATURE_COLUMNS),
            }
        )
        mlflow.log_metrics(
            {
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
            }
        )
        mlflow.set_tags(
            {
                "dataset_sha256": dataset_sha,
                "git_sha": git_sha,
                "serving_pattern": "model-baked-onnx",
                "quality_gate_min_r2": str(min_r2),
            }
        )

        # Enforce quality gate BEFORE exporting production artifacts
        if r2 < min_r2:
            mlflow.set_tag("quality_gate_status", "FAILED")
            raise RuntimeError(
                f"Model quality gate failed: R2={r2:.4f} is below threshold {min_r2:.2f}"
            )

        mlflow.set_tag("quality_gate_status", "PASSED")

        # Export ONNX model for deterministic CPU serving
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        initial_type = [("float_input", FloatTensorType([None, len(FEATURE_COLUMNS)]))]
        onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=15)
        with onnx_path.open("wb") as f:
            f.write(onnx_model.SerializeToString())

        # Save X_train reference baseline for Evidently drift monitoring
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        X_train.to_csv(reference_path, index=False)

        # Log sklearn model, register in MLflow Model Registry, and upload ONNX/reference artifacts
        mlflow.sklearn.log_model(
            model,
            artifact_path="sklearn_model",
            registered_model_name="donegal-mica-rf-onnx",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
        mlflow.log_artifact(str(reference_path), artifact_path="drift_baseline")

        run_id = run.info.run_id

    metrics_summary = {
        "run_id": run_id,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "dataset_sha256": dataset_sha,
        "git_sha": git_sha,
        "onnx_path": str(onnx_path),
        "reference_path": str(reference_path),
    }

    print(
        f"[train] Run ID: {run_id} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f} "
        f"(Quality Gate >= {min_r2:.2f} PASSED)"
    )
    print(f"[train] Exported ONNX model to {onnx_path}")
    print(f"[train] Exported reference training distribution ({len(X_train)} rows) to {reference_path}")
    return metrics_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Donegal Mica RandomForestRegressor, log to MLflow, and export ONNX."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--reference-out", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--min-r2", type=float, default=MIN_R2_QUALITY_GATE)
    args = parser.parse_args()

    train_and_export(
        clean_path=args.input,
        onnx_path=args.onnx_out,
        reference_path=args.reference_out,
        min_r2=args.min_r2,
    )


if __name__ == "__main__":
    main()
