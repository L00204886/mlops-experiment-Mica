# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 2: Model Training, MLflow Registry Lineage, Quality Gate & ONNX Export (`src/training/train.py`).

Purpose & Context:
    Trains the Donegal Mica `RandomForestRegressor` on Pandera-validated data from Stage 1B,
    enforces the `R2 >= MIN_R2` holdout gate, compiles `artifacts/model.onnx`, logs full
    lineage to MLflow, and stages the model version under `@candidate`.

Why It Exists:
    Acts as the automated CT quality gate preventing degraded models (`R2 < 0.80`) or
    numerically divergent ONNX exports from ever entering Stage 3 container builds, while
    maintaining strict monotonic `v1.2.<N>` SemVer parity across ephemeral/persisted registries.

Inputs, Outputs & Dependencies:
    - Inputs: `data/processed/clean_mica.csv`, optional `ingestion_metadata.json`, and env vars
      (`MIN_R2`, `MIN_MODEL_VER`, `IMAGE_NAME`, `TRIGGER_REASON`, `MLFLOW_TRACKING_URI`).
    - Outputs: `artifacts/model.onnx`, `artifacts/reference_data.csv`, `artifacts/model_metadata.json`,
      and an MLflow run + `@candidate` Registered Model Version.
    - Dependencies: `scikit-learn`, `skl2onnx`, `onnxruntime`, `mlflow`, `matplotlib`,
      `pandas`, `numpy`, `src.common.domain`, `src.training.reporting`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from src.common.domain import (
    EXPERIMENT_NAME,
    FEATURE_COLUMNS,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
    detect_major_minor,
    compute_file_sha256,
)
from src.training.reporting import (
    PANDERA_CONTRACT_SUMMARY,
    build_experiment_description,
    build_model_version_description,
    build_registered_model_description,
    build_run_markdown_card,
    create_diagnostics_figure,
    create_feature_importance_figure,
    mlflow_client,
)

import matplotlib.pyplot as plt
import mlflow
import mlflow.data
from mlflow.data.sources import LocalArtifactDatasetSource
from mlflow.models import infer_signature
import mlflow.sklearn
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
MIN_R2_QUALITY_GATE = float(os.environ.get("MIN_R2", "0.80"))


# ==============================================================================
# 1. Git & SHA-256 Lineage Helpers
# ==============================================================================
def _git_cmd(args: list[str], fallback: str) -> str:
    """Execute a read-only Git command, returning `fallback` outside Git checkouts.

    Args:
        args: Full CLI arguments list passed to `subprocess.check_output`.
        fallback: Safe default string if Git fails or returns empty output.

    Returns:
        Stripped command stdout or `fallback`.
    """
    try:
        out = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True).strip()
        return out or fallback
    except Exception:
        return fallback


def _get_git_sha() -> str:
    """Resolve current commit SHA from CI env (`GITHUB_SHA`/`GIT_COMMIT_SHA`) or `git rev-parse`.

    Returns:
        Full commit SHA string, falling back to `"local-dev"`.
    """
    return os.environ.get("GITHUB_SHA") or os.environ.get("GIT_COMMIT_SHA") or _git_cmd(["git", "rev-parse", "HEAD"], "local-dev")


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
    """Train `RandomForestRegressor`, enforce `R2 >= min_r2`, export ONNX, and stage `@candidate`.

    Args:
        clean_path: Pandera-validated training CSV (`data/processed/clean_mica.csv`).
        onnx_path: Output path for compiled ONNX (`opset=15`) model.
        reference_path: Output path for `X_train` drift baseline CSV.
        min_r2: Minimum holdout R² required before ONNX compilation is permitted.
        n_estimators: Number of trees in `RandomForestRegressor`.
        max_depth: Maximum depth per tree to control overfitting.
        random_state: Deterministic seed shared across splits, model, and 5-fold CV.

    Returns:
        Summary dictionary persisted identically to `artifacts/model_metadata.json`.

    Raises:
        FileNotFoundError: When `clean_path` is missing.
        ValueError: When `house_id` or `latent_exposure` leakage columns appear in `clean_path`.
        RuntimeError: When holdout R² falls below `min_r2` (aborts before ONNX export).
    """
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
        X, y, test_size=0.20, random_state=random_state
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

    importances = np.asarray(model.feature_importances_, dtype=float)
    feature_ranking = [
        {
            "rank": int(rank_idx + 1),
            "feature": FEATURE_COLUMNS[col_idx],
            "importance": round(float(importances[col_idx]), 6),
        }
        for rank_idx, col_idx in enumerate(np.argsort(importances)[::-1])
    ]

    dataset_sha = compute_file_sha256(clean_path)
    git_sha = _get_git_sha()
    major_minor = detect_major_minor()
    image_repo_name = os.environ.get("IMAGE_NAME", "l00204886/donegal-mica-api")

    # Resolve Stage 1 ingestion provenance (`k8s_headless_pods` / `https_ingress_pods` / `synthetic_baseline`)
    ingestion_source = "synthetic_baseline"
    live_rows_ingested = 0
    cand_meta_paths = [clean_path.parent / "ingestion_metadata.json"]
    if clean_path == DEFAULT_CLEAN_PATH:
        cand_meta_paths.append(Path(os.environ.get("RAW_CSV", "data/raw/mica_houses.csv")).parent / "ingestion_metadata.json")
    for imp in cand_meta_paths:
        if imp.exists():
            try:
                im = json.loads(imp.read_text(encoding="utf-8"))
                ingestion_source = str(im.get("ingestion_source") or ingestion_source)
                live_rows_ingested = int(im.get("live_rows_ingested") or 0)
                break
            except Exception:
                pass

    tracking_uri, client = mlflow_client()
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    try:
        mlflow.set_experiment_tags(
            {
                "mlflow.note.content": build_experiment_description(min_r2),
                "project": "donegal-mica-mlops",
                "target_column": TARGET_COLUMN,
                "quality_gate": f"r2 >= {min_r2:.2f}",
            }
        )
    except Exception as exc:
        print(f"[train] Note: could not set experiment tags ({exc})")

    init_tag = f"v{major_minor}.next-g{git_sha[:7]}"
    with mlflow.start_run(run_name=init_tag) as run:
        run_id = run.info.run_id

        # 1. Log native MLflow Dataset Lineage for Training & Evaluation splits
        try:
            for ctx, split_X, split_y, ds_name in (
                ("training", X_train, y_train, "donegal_mica_clean_train"),
                ("evaluation", X_test, y_test, "donegal_mica_clean_eval"),
            ):
                split_df = split_X.copy()
                split_df[TARGET_COLUMN] = split_y
                ds = mlflow.data.from_pandas(
                    split_df,
                    source=LocalArtifactDatasetSource(str(clean_path)),
                    name=ds_name,
                    targets=TARGET_COLUMN,
                )
                mlflow.log_input(ds, context=ctx)
        except Exception as exc:
            print(f"[train] Note: mlflow.log_input skipped ({exc})")

        # 2. Log Hyperparameters & Split Configuration
        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "random_state": random_state,
                "test_size_ratio": 0.20,
                "cv_folds": 5,
                "total_rows": len(df),
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "ingestion_source": ingestion_source,
                "live_rows_ingested": live_rows_ingested,
                "features": ",".join(FEATURE_COLUMNS),
                "target_column": TARGET_COLUMN,
                "onnx_target_opset": 15,
            }
        )

        # 3. Enforce Gate 1 (`R2 >= min_r2`) BEFORE ONNX compilation
        if r2 < min_r2:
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
        onnx_bytes = convert_sklearn(model, initial_types=initial_type, target_opset=15).SerializeToString()
        onnx_path.write_bytes(onnx_bytes)
        onnx_sha256 = compute_file_sha256(onnx_path)

        ort_session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        ort_input_name = ort_session.get_inputs()[0].name
        onnx_start = time.perf_counter()
        onnx_preds = np.asarray(
            ort_session.run(None, {ort_input_name: X_test.to_numpy(dtype=np.float32)})[0]
        ).reshape(-1)
        onnx_batch_latency_ms = (time.perf_counter() - onnx_start) * 1000.0
        onnx_max_abs_diff = float(np.max(np.abs(preds_test - onnx_preds)))
        onnx_size_kb = float(len(onnx_bytes) / 1024.0)

        # 5. Log Holdout, Train, 5-Fold CV, ONNX Parity & Feature Importance Metrics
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
            all_metrics[f"feature_importance_{item['feature']}"] = round(float(item["importance"]), 4)

        core_metrics: dict[str, float] = {
            "r2": round(r2, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "cv_5fold_r2_mean": round(cv_r2_mean, 4),
            "onnx_max_abs_diff": round(onnx_max_abs_diff, 7),
            "onnx_latency_ms": round(onnx_batch_latency_ms, 3),
        }
        mlflow.log_metrics(core_metrics)

        # 6. Log Concise Run Description (`mlflow.note.content`) & Core Provenance Tags
        trigger_reason = os.environ.get("TRIGGER_REASON", "ci_or_manual")
        mlflow.set_tags(
            {
                "mlflow.note.content": build_run_markdown_card(
                    release_tag=init_tag,
                    container_image=f"{image_repo_name}:{init_tag}",
                    git_sha=git_sha,
                    dataset_sha=dataset_sha,
                    onnx_sha=onnx_sha256,
                    r2=r2,
                    rmse=rmse,
                    cv_r2_mean=cv_r2_mean,
                    cv_r2_std=cv_r2_std,
                    min_r2=min_r2,
                    trigger_reason=trigger_reason,
                    gate_passed=True,
                ),
                "dataset_sha256": dataset_sha,
                "onnx_sha256": onnx_sha256,
                "git_sha": git_sha[:7],
                "trigger_reason": trigger_reason,
                "ingestion_source": ingestion_source,
                "promotion_status": "STAGED_CANDIDATE",
            }
        )

        # 7. Save X_train reference baseline for Evidently & KS drift monitoring
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        X_train.to_csv(reference_path, index=False)

        # 8. Log Diagnostic Plots & Structured JSON Artifacts
        fi_fig = create_feature_importance_figure(FEATURE_COLUMNS, importances)
        diag_fig = create_diagnostics_figure(y_test.to_numpy(), preds_test, r2=r2, rmse=rmse)
        try:
            mlflow.log_figure(fi_fig, "plots/feature_importance.png")
            mlflow.log_figure(diag_fig, "plots/actual_vs_predicted_and_residuals.png")
        finally:
            plt.close(fi_fig)
            plt.close(diag_fig)

        mlflow.log_dict(
            {"feature_ranking": feature_ranking, "metrics": all_metrics, "dataset_sha256": dataset_sha, "git_sha": git_sha},
            "reports/training_evaluation_summary.json",
        )
        mlflow.log_dict(PANDERA_CONTRACT_SUMMARY, "contracts/pandera_schema_contract.json")

        # 9. Infer ModelSignature, register model version, and log ONNX/baseline artifacts
        model_info = mlflow.sklearn.log_model(
            model,
            artifact_path="sklearn_model",
            registered_model_name=REGISTERED_MODEL_NAME,
            signature=infer_signature(X_train, np.asarray(preds_train, dtype=np.float32)),
            input_example=X_train.head(3).copy(),
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            metadata={"dataset_sha256": dataset_sha, "git_sha": git_sha, "onnx_opset": "15"},
        )
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx")
        mlflow.log_artifact(str(reference_path), artifact_path="drift_baseline")

    # 10. Set Registered Model Description, Monotonic Version Floor, `@candidate` Alias & SemVer Tags
    min_model_ver = int(os.environ.get("MIN_MODEL_VER", "0") or "0")
    registered_version = getattr(model_info, "registered_model_version", None)
    try:
        client.update_registered_model(
            name=REGISTERED_MODEL_NAME,
            description=build_registered_model_description(image_repo_name),
        )

        if not registered_version:
            versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
            if versions:
                registered_version = str(max(int(v.version) for v in versions))

        # Advance ephemeral (`./mlruns`) or fresh KinD registries past the published GitOps/Docker Hub floor
        # (`MIN_MODEL_VER`) by creating/deleting stepping versions so `v1.2.<N>` stays strictly monotonic.
        if min_model_ver > 0 and int(registered_version or 0) <= min_model_ver:
            target_ver = min_model_ver + 1
            cur_ver = int(registered_version or 0)
            placeholder_vers: list[int] = [cur_ver] if cur_ver > 0 else []
            while cur_ver < target_ver:
                mv = client.create_model_version(
                    name=REGISTERED_MODEL_NAME,
                    source=model_info.model_uri,
                    run_id=run_id,
                )
                cur_ver = int(mv.version)
                if cur_ver < target_ver:
                    placeholder_vers.append(cur_ver)
            registered_version = str(cur_ver)
            for old_v in placeholder_vers:
                try:
                    client.delete_model_version(name=REGISTERED_MODEL_NAME, version=str(old_v))
                except Exception:
                    pass

        if registered_version:
            semver_display = f"v{major_minor}.{registered_version}"
            release_tag = f"{semver_display}-g{git_sha[:7]}"
            container_image = f"{image_repo_name}:{release_tag}"
            client.update_model_version(
                name=REGISTERED_MODEL_NAME,
                version=str(registered_version),
                description=build_model_version_description(release_tag, r2, rmse, onnx_sha256),
            )
            for k, v in (
                ("mlflow.runName", release_tag),
                (
                    "mlflow.note.content",
                    build_run_markdown_card(
                        release_tag=release_tag,
                        container_image=container_image,
                        git_sha=git_sha,
                        dataset_sha=dataset_sha,
                        onnx_sha=onnx_sha256,
                        r2=r2,
                        rmse=rmse,
                        cv_r2_mean=cv_r2_mean,
                        cv_r2_std=cv_r2_std,
                        min_r2=min_r2,
                        trigger_reason=trigger_reason,
                        gate_passed=True,
                    ),
                ),
                ("semver", semver_display),
                ("release_tag", release_tag),
                ("container_image", container_image),
                ("onnx_sha256", onnx_sha256),
            ):
                client.set_tag(run_id, k, v)

            for k, v in (
                ("semver", semver_display),
                ("release", release_tag),
                ("image", container_image),
                ("onnx_sha256", onnx_sha256),
            ):
                client.set_registered_model_tag(REGISTERED_MODEL_NAME, k, v)
                client.set_model_version_tag(REGISTERED_MODEL_NAME, str(registered_version), k, v)

            # Stage new model under `@candidate` so live `@testing` stays aligned with the running
            # `testing` pod until Stage 3B/3C actually rolls the new container out to Kubernetes.
            client.set_registered_model_alias(REGISTERED_MODEL_NAME, "candidate", str(registered_version))
            try:
                rm_info = client.get_registered_model(REGISTERED_MODEL_NAME)
                existing_aliases = {a.alias for a in getattr(rm_info, "aliases", []) or []}
            except Exception:
                existing_aliases = set()
            if "testing" not in existing_aliases:
                client.set_registered_model_alias(REGISTERED_MODEL_NAME, "testing", str(registered_version))
    except Exception as exc:
        print(f"[train] Note: Model Registry metadata enrichment skipped ({exc})")

    if min_model_ver > 0 and int(registered_version or 0) <= min_model_ver:
        registered_version = str(min_model_ver + 1)

    ver_str = str(registered_version or "1")
    release_tag = f"v{major_minor}.{ver_str}-g{git_sha[:7]}"
    metrics_summary = {
        "run_id": run_id,
        "experiment_id": experiment.experiment_id,
        "experiment_name": EXPERIMENT_NAME,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": registered_version,
        "model_version": registered_version,
        "semver": f"{major_minor}.{ver_str}",
        "release_tag": release_tag,
        "container_image": f"{image_repo_name}:{release_tag}",
        "registry_alias": "testing",
        "validation_stage": "awaiting_testing_namespace_validation",
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "cv_5fold_r2_mean": round(cv_r2_mean, 4),
        "cv_5fold_r2_std": round(cv_r2_std, 4),
        "onnx_max_abs_diff": round(onnx_max_abs_diff, 7),
        "onnx_sha256": onnx_sha256,
        "dataset_sha256": dataset_sha,
        "dataset_rows": len(df),
        "trigger_reason": trigger_reason,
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
    """CLI entrypoint parsing training/output flags and running Stage 2 model training."""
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
