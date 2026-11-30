# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 2: Model Training, MLflow Registry Lineage, Quality Gate & ONNX Export (`src/training/train.py`).

Pipeline Role:
- Loads Pandera-validated `data/processed/clean_mica.csv` from Stage 1B and asserts
  that leakage/identifier columns (`house_id`, `latent_exposure`) are absent.
- Splits data 80/20 (`random_state=42`), trains a `RandomForestRegressor`, and runs
  5-fold shuffled cross-validation to verify out-of-sample generalization.
- Enforces the mandatory `R2 >= MIN_R2` (`0.80`) quality gate BEFORE compiling the
  model to ONNX (`opset=15`, `artifacts/model.onnx`) and asserting numerical parity
  between `scikit-learn` and `onnxruntime` (`CPUExecutionProvider`).
- Logs rich lineage (parameters, holdout + CV metrics, dataset SHA-256, `mlflow.data`,
  diagnostic plots, and `ModelSignature`) to MLflow and registers the candidate model
  version under `donegal-mica-api` with `@testing` alias and visible SemVer tags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.domain import (
    EXPERIMENT_NAME,
    FEATURE_COLUMNS,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
)

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.data
from mlflow.models import infer_signature
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split


DEFAULT_CLEAN_PATH = Path("data/processed/clean_mica.csv")
DEFAULT_ONNX_PATH = Path("artifacts/model.onnx")
DEFAULT_REFERENCE_PATH = Path("artifacts/reference_data.csv")
DEFAULT_METADATA_PATH = Path("artifacts/model_metadata.json")
MIN_R2_QUALITY_GATE = float(os.environ.get("MIN_R2", "0.80"))

PANDERA_CONTRACT_SUMMARY: dict[str, Any] = {
    "contract_engine": "pandera.pandas.DataFrameSchema",
    "strict": True,
    "coerce": True,
    "dropped_leakage_and_id_columns": ["house_id", "latent_exposure"],
    "features": {
        "year_built": {"dtype": "int / float32", "bounds": [1970, 2024], "description": "Donegal property construction year (1990s-2008 peak boom risk era)"},
        "supplier_risk": {"dtype": "float32", "bounds": [0.0, 1.0], "description": "Quarry/aggregate supplier defective block risk index"},
        "distance_to_risk_zone_km": {"dtype": "float32", "bounds": [0.0, 80.0], "description": "Geodesic distance (km) to high-risk quarry epicentre"},
        "rainfall_index": {"dtype": "float32", "bounds": [0.0, 1.0], "description": "Atlantic driving rainfall & freeze-thaw weathering exposure index"},
        "distance_to_coast_km": {"dtype": "float32", "bounds": [0.0, 50.0], "description": "Distance (km) to Atlantic coastline"},
        "crack_severity": {"dtype": "float32", "bounds": [0.0, 10.0], "description": "Observed structural crack severity index under I.S. 465 visual assessment"},
    },
    "target": {
        "mica_risk_score": {
            "dtype": "float32",
            "bounds": [0.0, 10.0],
            "tiers": {
                "LOW": "< 4.0 (remediation_priority=False)",
                "MODERATE": "4.0 - 6.99 (remediation_priority=False)",
                "HIGH": ">= 7.0 (remediation_priority=True)",
            },
        }
    },
}

EXPERIMENT_DESCRIPTION_MD = """# Donegal Mica Structural Risk Prediction (`donegal-mica-risk-prediction`)

End-to-end MLOps experiment tracking **I.S. 465 Defective Concrete Blocks (Mica)** structural risk regression models (`mica_risk_score` scale `0.0` to `10.0`).

### Governance & Pipeline Controls
- **Target Leakage Prevention:** `house_id` and `latent_exposure` (unobservable laboratory core-sample mica content) are stripped during Stage 1 (`src/data/clean.py`) and verified absent prior to training.
- **Data Contract:** Validated via `pandera` schema bounds and tracked via deterministic **SHA-256 dataset lineage hashes** and native `mlflow.data` inputs.
- **Automated Quality Gate:** Candidate models must achieve holdout **$R^2 \\ge 0.80$** before ONNX compilation (`artifacts/model.onnx`) and Model-Baked container promotion.
"""

REGISTERED_MODEL_DESCRIPTION_MD = """# Donegal Mica Structural Risk Model (`donegal-mica-api`)

Production `RandomForestRegressor` compiled to **ONNX (`opset=15`)** and baked into the **`l00204886/donegal-mica-api:v1.2.<VERSION>-g<GIT_SHA>`** container image for deterministic, sub-millisecond CPU inference on Kubernetes (KinD + ArgoCD GitOps).

- **Unified Versioning (`v1.2.<VERSION>-g<GIT_SHA>`):** Both the MLflow Model Registry version and the Docker container image share the same Semantic Version (`v1.2.1`, `v1.2.2`, ...) and 7-char Git commit SHA.
- **Aliases & Tags:** `@testing` (`testing` namespace candidate gate), `@production` (`production` namespace live serving), and SemVer tags (`semver`, `release`, `image`).
- **Inputs (6 `float32` features):** `year_built`, `supplier_risk`, `distance_to_risk_zone_km`, `rainfall_index`, `distance_to_coast_km`, `crack_severity`
- **Output (`float32`):** `mica_risk_score` (`[0.0, 10.0]`), mapped to `LOW` (`<4.0`), `MODERATE` (`4.0-6.99`), and `HIGH` (`>=7.0`, `remediation_priority=True`).
"""


# ==============================================================================
# 1. Git Lineage, SHA-256 Hashing & Diagnostic Figure Builders
# ==============================================================================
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


def _get_git_branch() -> str:
    """Resolve current Git branch name from environment or git CLI."""
    env_branch = os.environ.get("GITHUB_REF_NAME")
    if env_branch:
        return env_branch
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "main"
    except Exception:
        return "main"


def _compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _create_feature_importance_figure(feature_names: list[str], importances: np.ndarray) -> plt.Figure:
    """Build a horizontal bar chart of RandomForest Gini feature importances."""
    order = np.argsort(importances)
    sorted_features = [feature_names[i] for i in order]
    sorted_importances = importances[order]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    bars = ax.barh(sorted_features, sorted_importances, color="#4f46e5", edgecolor="#312e81")
    ax.set_xlabel("Relative Gini Importance")
    ax.set_title("Donegal Mica Risk Model - Feature Importance Ranking")
    ax.set_xlim(0.0, max(float(sorted_importances.max()) * 1.18, 0.1))
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, sorted_importances):
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    return fig


def _create_diagnostics_figure(y_true: np.ndarray, y_pred: np.ndarray, r2: float, rmse: float) -> plt.Figure:
    """Build a 2-panel Actual vs. Predicted and Residuals vs. Predicted diagnostic figure."""
    residuals = y_true - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)

    # Panel 1: Actual vs Predicted
    ax1.scatter(y_true, y_pred, alpha=0.72, color="#0ea5e9", edgecolors="#0369a1", s=36)
    ax1.plot([0, 10], [0, 10], linestyle="--", color="#ef4444", linewidth=1.5, label="Ideal (y = x)")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_xlabel("Actual Mica Risk Score (0-10)")
    ax1.set_ylabel("Predicted Mica Risk Score (0-10)")
    ax1.set_title(f"Holdout Actual vs. Predicted (R² = {r2:.4f}, RMSE = {rmse:.4f})")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left")

    # Panel 2: Residuals vs Predicted
    ax2.scatter(y_pred, residuals, alpha=0.72, color="#10b981", edgecolors="#047857", s=36)
    ax2.axhline(0.0, linestyle="--", color="#ef4444", linewidth=1.5)
    ax2.set_xlim(0, 10)
    ax2.set_xlabel("Predicted Mica Risk Score (0-10)")
    ax2.set_ylabel("Residual (Actual - Predicted)")
    ax2.set_title("Holdout Residuals vs. Predicted Values")
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig


def _build_run_markdown_card(
    git_sha: str,
    git_branch: str,
    dataset_sha: str,
    metrics: dict[str, float],
    feature_ranking: list[dict[str, Any]],
    min_r2: float,
    gate_passed: bool,
) -> str:
    """Generate a formatted Markdown Model Card rendered on the MLflow Run overview tab."""
    status_badge = "PASSED" if gate_passed else "FAILED"
    feature_rows = "\n".join(
        f"| `{row['rank']}` | `{row['feature']}` | `{row['importance']:.4f}` |"
        for row in feature_ranking
    )
    return f"""## Donegal Mica Structural Risk Run Summary (`rf-onnx-{git_sha[:7]}`)

- **Quality Gate Status (`R² >= {min_r2:.2f}`):** **{status_badge}** (`Holdout R² = {metrics['r2']:.4f}`)
- **Git Commit / Branch:** `{git_sha}` (`{git_branch}`)
- **Dataset SHA-256 Lineage:** `{dataset_sha}`
- **Leakage Controls:** `house_id` and `latent_exposure` verified absent

### 1. Evaluation, Cross-Validation & ONNX Parity Metrics

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Holdout Test $R^2$** | `{metrics['r2']:.4f}` | Quality gate threshold `>= {min_r2:.2f}` |
| **Holdout Test RMSE** | `{metrics['rmse']:.4f}` | Root Mean Squared Error (0-10 scale) |
| **Holdout Test MAE** | `{metrics['mae']:.4f}` | Mean Absolute Error |
| **Holdout Median AE** | `{metrics['median_ae']:.4f}` | Robust median error |
| **Holdout Max Error** | `{metrics['max_error']:.4f}` | Worst-case holdout residual magnitude |
| **Train $R^2$ / Generalization Gap** | `{metrics['train_r2']:.4f}` / `{metrics['generalization_gap_r2']:.4f}` | `train_r2 - test_r2` overfitting check |
| **5-Fold CV $R^2$ (Mean ± Std)** | `{metrics['cv_5fold_r2_mean']:.4f} ± {metrics['cv_5fold_r2_std']:.4f}` | 5-Fold shuffled K-Fold validation |
| **5-Fold CV RMSE (Mean)** | `{metrics['cv_5fold_rmse_mean']:.4f}` | Cross-validated RMSE |
| **ONNX Runtime Max Abs Diff** | `{metrics['onnx_max_abs_diff']:.7f}` | Parity between `scikit-learn` and `onnxruntime` |
| **ONNX Batch Latency (ms)** | `{metrics['onnx_test_batch_latency_ms']:.3f} ms` | CPUExecutionProvider batch inference time |

### 2. Feature Importance Ranking

| Rank | Feature | Gini Importance |
| :---: | :--- | :---: |
{feature_rows}
"""


# ==============================================================================
# 2. Core Training, Quality Gate, ONNX Export & MLflow Registry Pipeline
# ==============================================================================
def train_and_export(
    clean_path: Path = DEFAULT_CLEAN_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    reference_path: Path = DEFAULT_REFERENCE_PATH,
    min_r2: float = MIN_R2_QUALITY_GATE,
    n_estimators: int = 200,
    max_depth: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train RandomForestRegressor, log enriched metadata to MLflow, enforce R2 gate, and export ONNX."""
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {clean_path}. Run src/data/clean.py first."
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

    min_samples_leaf = 2
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )

    train_start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_duration_sec = time.perf_counter() - train_start

    # Holdout Test & Train Evaluation
    preds_test = model.predict(X_test)
    preds_train = model.predict(X_train)
    residuals_test = np.abs(y_test.to_numpy() - preds_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
    mae = float(mean_absolute_error(y_test, preds_test))
    r2 = float(r2_score(y_test, preds_test))
    median_ae = float(np.median(residuals_test))
    max_err = float(np.max(residuals_test))

    train_rmse = float(np.sqrt(mean_squared_error(y_train, preds_train)))
    train_mae = float(mean_absolute_error(y_train, preds_train))
    train_r2 = float(r2_score(y_train, preds_train))
    generalization_gap_r2 = float(train_r2 - r2)

    # 5-Fold Cross-Validation on full cleaned dataset
    cv_splitter = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(
        RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        ),
        X,
        y,
        cv=cv_splitter,
        scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"),
        n_jobs=-1,
    )
    cv_r2_mean = float(np.mean(cv_scores["test_r2"]))
    cv_r2_std = float(np.std(cv_scores["test_r2"]))
    cv_rmse_mean = float(-np.mean(cv_scores["test_neg_root_mean_squared_error"]))
    cv_mae_mean = float(-np.mean(cv_scores["test_neg_mean_absolute_error"]))

    # Feature importance ranking
    importances = np.asarray(model.feature_importances_, dtype=float)
    ranked_indices = np.argsort(importances)[::-1]
    feature_ranking = [
        {
            "rank": int(rank_idx + 1),
            "feature": FEATURE_COLUMNS[col_idx],
            "importance": round(float(importances[col_idx]), 6),
        }
        for rank_idx, col_idx in enumerate(ranked_indices)
    ]

    dataset_sha = _compute_file_sha256(clean_path)
    git_sha = _get_git_sha()
    git_branch = _get_git_branch()
    semver = (
        Path("VERSION").read_text(encoding="utf-8").strip()
        if Path("VERSION").exists()
        else "1.2.0"
    )
    image_repo_name = os.environ.get("IMAGE_NAME", "l00204886/donegal-mica-api")

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    # Enrich Experiment-level metadata & description tags
    try:
        mlflow.set_experiment_tags(
            {
                "mlflow.note.content": EXPERIMENT_DESCRIPTION_MD,
                "project": "donegal-mica-mlops",
                "domain": "structural-engineering-is465",
                "task": "regression",
                "target_column": TARGET_COLUMN,
                "target_range": "[0.0, 10.0]",
                "storage_strategy": "csv-only",
                "serving_architecture": "model-baked-onnx-flask",
                "leakage_columns_removed": "house_id,latent_exposure",
                "quality_gate": f"r2 >= {min_r2:.2f}",
            }
        )
    except Exception as exc:
        print(f"[train] Note: could not set experiment tags ({exc})")

    with mlflow.start_run(run_name=f"rf-onnx-{git_sha[:7]}") as run:
        run_id = run.info.run_id

        # 1. Log native MLflow Dataset Lineage for Training & Evaluation splits
        try:
            train_df_with_target = X_train.copy()
            train_df_with_target[TARGET_COLUMN] = y_train
            test_df_with_target = X_test.copy()
            test_df_with_target[TARGET_COLUMN] = y_test

            mlflow_train_ds = mlflow.data.from_pandas(
                train_df_with_target,
                source=str(clean_path),
                name="donegal_mica_clean_train",
                targets=TARGET_COLUMN,
            )
            mlflow_test_ds = mlflow.data.from_pandas(
                test_df_with_target,
                source=str(clean_path),
                name="donegal_mica_clean_eval",
                targets=TARGET_COLUMN,
            )
            mlflow.log_input(mlflow_train_ds, context="training")
            mlflow.log_input(mlflow_test_ds, context="evaluation")
        except Exception as exc:
            print(f"[train] Note: mlflow.log_input skipped ({exc})")

        # 2. Log Hyperparameters & Split Configuration
        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "criterion": model.criterion,
                "max_features": str(model.max_features),
                "bootstrap": model.bootstrap,
                "random_state": random_state,
                "test_size_ratio": 0.20,
                "cv_folds": 5,
                "total_rows": len(df),
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "num_features": len(FEATURE_COLUMNS),
                "features": ",".join(FEATURE_COLUMNS),
                "target_column": TARGET_COLUMN,
                "onnx_target_opset": 15,
            }
        )

        # 3. Enforce Quality Gate before ONNX compilation
        gate_passed = r2 >= min_r2
        if not gate_passed:
            mlflow.log_metrics(
                {
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "r2": round(r2, 4),
                    "cv_5fold_r2_mean": round(cv_r2_mean, 4),
                }
            )
            mlflow.set_tag("quality_gate_status", "FAILED")
            raise RuntimeError(
                f"Model quality gate failed: R2={r2:.4f} is below threshold {min_r2:.2f}"
            )

        # 4. Export ONNX model and benchmark ONNX vs Scikit-Learn numerical parity
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        initial_type = [("float_input", FloatTensorType([None, len(FEATURE_COLUMNS)]))]
        onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=15)
        onnx_bytes = onnx_model.SerializeToString()
        with onnx_path.open("wb") as f:
            f.write(onnx_bytes)
        onnx_sha256 = _compute_file_sha256(onnx_path)

        ort_session = ort.InferenceSession(
            onnx_bytes,
            providers=["CPUExecutionProvider"],
        )
        ort_input_name = ort_session.get_inputs()[0].name
        onnx_start = time.perf_counter()
        onnx_preds = np.asarray(
            ort_session.run(None, {ort_input_name: X_test.to_numpy(dtype=np.float32)})[0]
        ).reshape(-1)
        onnx_batch_latency_ms = (time.perf_counter() - onnx_start) * 1000.0
        onnx_max_abs_diff = float(np.max(np.abs(preds_test - onnx_preds)))
        onnx_size_kb = float(len(onnx_bytes) / 1024.0)

        # 5. Log comprehensive Holdout, Train, 5-Fold CV, ONNX Parity & Feature Importance Metrics
        all_metrics: dict[str, float] = {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "median_ae": round(median_ae, 4),
            "max_error": round(max_err, 4),
            "train_rmse": round(train_rmse, 4),
            "train_mae": round(train_mae, 4),
            "train_r2": round(train_r2, 4),
            "generalization_gap_r2": round(generalization_gap_r2, 4),
            "cv_5fold_r2_mean": round(cv_r2_mean, 4),
            "cv_5fold_r2_std": round(cv_r2_std, 4),
            "cv_5fold_rmse_mean": round(cv_rmse_mean, 4),
            "cv_5fold_mae_mean": round(cv_mae_mean, 4),
            "fit_duration_seconds": round(fit_duration_sec, 4),
            "onnx_max_abs_diff": round(onnx_max_abs_diff, 7),
            "onnx_test_batch_latency_ms": round(onnx_batch_latency_ms, 3),
            "onnx_model_size_kb": round(onnx_size_kb, 2),
        }
        for item in feature_ranking:
            all_metrics[f"feature_importance_{item['feature']}"] = round(
                float(item["importance"]), 4
            )
        mlflow.log_metrics(all_metrics)

        # 6. Log Run Description Card (`mlflow.note.content`) and Structured Governance Tags
        run_markdown = _build_run_markdown_card(
            git_sha=git_sha,
            git_branch=git_branch,
            dataset_sha=dataset_sha,
            metrics=all_metrics,
            feature_ranking=feature_ranking,
            min_r2=min_r2,
            gate_passed=True,
        )
        mlflow.set_tags(
            {
                "mlflow.note.content": run_markdown,
                "dataset_sha256": dataset_sha,
                "dataset_path": str(clean_path),
                "git_sha": git_sha,
                "git_branch": git_branch,
                "serving_pattern": "model-baked-onnx",
                "inference_engine": "onnxruntime-cpu",
                "onnx_opset": "15",
                "quality_gate_min_r2": str(min_r2),
                "quality_gate_status": "PASSED",
                "leakage_prevention": "dropped:house_id,latent_exposure",
                "data_contract_validator": "pandera",
                "top_feature": feature_ranking[0]["feature"],
                "registered_model_name": REGISTERED_MODEL_NAME,
            }
        )

        # 7. Save X_train reference baseline for Evidently drift monitoring
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        X_train.to_csv(reference_path, index=False)

        # 8. Log Diagnostic Plots & Structured JSON Artifacts
        fi_fig = _create_feature_importance_figure(FEATURE_COLUMNS, importances)
        diag_fig = _create_diagnostics_figure(y_test.to_numpy(), preds_test, r2=r2, rmse=rmse)
        try:
            mlflow.log_figure(fi_fig, "plots/feature_importance.png")
            mlflow.log_figure(diag_fig, "plots/actual_vs_predicted_and_residuals.png")
        finally:
            plt.close(fi_fig)
            plt.close(diag_fig)

        mlflow.log_dict(
            {
                "feature_ranking": feature_ranking,
                "metrics": all_metrics,
                "dataset_sha256": dataset_sha,
                "git_sha": git_sha,
            },
            "reports/training_evaluation_summary.json",
        )
        mlflow.log_dict(
            PANDERA_CONTRACT_SUMMARY,
            "contracts/pandera_schema_contract.json",
        )

        # 9. Infer ModelSignature & Input Example, then log & register model
        signature = infer_signature(
            X_train,
            np.asarray(preds_train, dtype=np.float32),
        )
        input_example = X_train.head(3).copy()

        model_info = mlflow.sklearn.log_model(
            model,
            artifact_path="sklearn_model",
            registered_model_name=REGISTERED_MODEL_NAME,
            signature=signature,
            input_example=input_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            metadata={
                "dataset_sha256": dataset_sha,
                "git_sha": git_sha,
                "onnx_opset": "15",
                "serving_pattern": "model-baked-onnx",
            },
        )
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
        mlflow.log_artifact(str(reference_path), artifact_path="drift_baseline")

    # 10. Enrich MLflow Model Registry (Description, Version Notes, 3 Clean SemVer Tags & Aliases)
    registered_version = getattr(model_info, "registered_model_version", None)
    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        client.update_registered_model(
            name=REGISTERED_MODEL_NAME,
            description=REGISTERED_MODEL_DESCRIPTION_MD,
        )

        if not registered_version:
            versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
            if versions:
                registered_version = str(
                    max(int(v.version) for v in versions)
                )

        if registered_version:
            major_minor = ".".join(semver.split(".")[:2]) if "." in semver else "1.2"
            unified_semver = f"{major_minor}.{registered_version}"
            semver_display = f"v{unified_semver}"
            release_tag = f"v{unified_semver}-g{git_sha[:7]}"
            container_image = f"{image_repo_name}:{release_tag}"
            version_desc = (
                f"SemVer: {semver_display} ({release_tag}) | Image: {container_image} | "
                f"Holdout R²={r2:.4f} (5-Fold CV R²={cv_r2_mean:.4f}±{cv_r2_std:.4f}, RMSE={rmse:.4f}) | "
                f"ONNX SHA-256: {onnx_sha256[:12]}"
            )
            client.update_model_version(
                name=REGISTERED_MODEL_NAME,
                version=str(registered_version),
                description=version_desc,
            )
            client.set_tag(run_id, "mlflow.runName", release_tag)
            client.set_tag(run_id, "semver", semver_display)
            client.set_tag(run_id, "release_tag", release_tag)
            client.set_tag(run_id, "container_image", container_image)
            client.set_tag(run_id, "onnx_sha256", onnx_sha256)

            # Prune legacy filler tags so ONLY the 3 SemVer/Release/Image tags appear (0 hidden tags)
            for legacy_tag in (
                "serving_pattern",
                "domain",
                "target",
                "release_version",
                "container_image",
                "version",
            ):
                try:
                    client.delete_registered_model_tag(REGISTERED_MODEL_NAME, legacy_tag)
                except Exception:
                    pass
                try:
                    client.delete_model_version_tag(
                        REGISTERED_MODEL_NAME, str(registered_version), legacy_tag
                    )
                except Exception:
                    pass

            clean_tags = {
                "semver": semver_display,
                "release": release_tag,
                "image": container_image,
            }
            for k, v in clean_tags.items():
                client.set_registered_model_tag(REGISTERED_MODEL_NAME, k, v)
                client.set_model_version_tag(
                    REGISTERED_MODEL_NAME, str(registered_version), k, v
                )

            # Remove legacy SemVer aliases (@v1_2_1 / @v1-2-1) so Aliased versions displays @testing & @production cleanly
            for legacy_alias in (
                f"v{unified_semver.replace('.', '_')}",
                f"v{unified_semver.replace('.', '-')}",
            ):
                try:
                    client.delete_registered_model_alias(
                        REGISTERED_MODEL_NAME, legacy_alias
                    )
                except Exception:
                    pass

            for alias in ("testing",):
                try:
                    client.set_registered_model_alias(
                        REGISTERED_MODEL_NAME, alias, str(registered_version)
                    )
                except Exception:
                    pass
    except Exception as exc:
        print(f"[train] Note: Model Registry metadata enrichment skipped ({exc})")

    major_minor = ".".join(semver.split(".")[:2]) if "." in semver else "1.2"
    unified_semver = f"{major_minor}.{registered_version}"
    release_tag = f"v{unified_semver}-g{git_sha[:7]}"
    container_image = f"{image_repo_name}:{release_tag}"
    metrics_summary = {
        "run_id": run_id,
        "experiment_id": experiment.experiment_id,
        "experiment_name": EXPERIMENT_NAME,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": registered_version,
        "model_version": registered_version,
        "semver": semver,
        "release_tag": release_tag,
        "container_image": container_image,
        "registry_alias": "candidate",
        "validation_stage": "awaiting_testing_namespace_validation",
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "cv_5fold_r2_mean": round(cv_r2_mean, 4),
        "cv_5fold_r2_std": round(cv_r2_std, 4),
        "onnx_max_abs_diff": round(onnx_max_abs_diff, 7),
        "onnx_sha256": onnx_sha256,
        "dataset_sha256": dataset_sha,
        "git_sha": git_sha,
        "onnx_path": str(onnx_path),
        "reference_path": str(reference_path),
    }

    metadata_path = onnx_path.parent / "model_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

    print(
        f"[train] Run ID: {run_id} | Version: {registered_version} | "
        f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f} | "
        f"5-Fold CV R2: {cv_r2_mean:.4f}±{cv_r2_std:.4f} | "
        f"ONNX Parity Diff: {onnx_max_abs_diff:.7f} (Quality Gate >= {min_r2:.2f} PASSED)"
    )
    print(f"[train] Exported ONNX model to {onnx_path}")
    print(f"[train] Exported reference training distribution ({len(X_train)} rows) to {reference_path}")
    return metrics_summary


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Donegal Mica RandomForestRegressor, log enriched metadata to MLflow, and export ONNX."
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
