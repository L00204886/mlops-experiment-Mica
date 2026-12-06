# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""MLflow Diagnostic Plots, Markdown Model Cards & Governance Metadata (`src/training/reporting.py`)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

# Fall back to a persistent temp cache only when `~/.matplotlib` is non-writable (e.g. non-root CI pods).
if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = Path.home() / ".matplotlib"
    if not (os.access(_default_mpl, os.W_OK) if _default_mpl.exists() else os.access(Path.home(), os.W_OK)):
        _fallback_mpl = Path(tempfile.gettempdir()) / "matplotlib-cache"
        _fallback_mpl.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_fallback_mpl)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common.domain import detect_major_minor


import numpy as np


# ==============================================================================
# 1. TLS CA Configuration & Pandera Data Contract Governance Metadata
# ==============================================================================
def configure_mlflow_tls(tracking_uri: str) -> None:
    """Configure verified mkcert CA trust for HTTPS MLflow, or quiet explicit insecure opt-in."""
    if os.environ.get("MLFLOW_TRACKING_INSECURE_TLS", "").lower() in ("true", "1"):
        os.environ.pop("MLFLOW_TRACKING_SERVER_CERT_PATH", None)
        import urllib3
        from urllib3.exceptions import InsecureRequestWarning

        urllib3.disable_warnings(InsecureRequestWarning)
        return

    ca_bundle = Path("certs/rootCA.pem")
    if tracking_uri.startswith("https://") and ca_bundle.exists():
        os.environ.setdefault("MLFLOW_TRACKING_SERVER_CERT_PATH", str(ca_bundle.resolve()))


def mlflow_client(default_uri: str = "./mlruns") -> tuple[str, Any]:
    """Resolve `MLFLOW_TRACKING_URI`, configure TLS + tracking URI once, and return `(uri, MlflowClient)`."""
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", default_uri)
    configure_mlflow_tls(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri, MlflowClient(tracking_uri=tracking_uri)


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

# ==============================================================================
# 2. Concise MLflow Experiment, Registered Model & Version Descriptions
# ==============================================================================
def build_experiment_description(min_r2: float = 0.80) -> str:
    """Return a concise Experiment overview rendered at the top of the MLflow Experiment page."""
    return (
        f"I.S. 465 Donegal Mica structural risk regression (`mica_risk_score` on a `0.0–10.0` scale). "
        f"Enforces Pandera data contracts (`house_id` and `latent_exposure` leakage removed) and a "
        f"holdout quality gate (`R² >= {min_r2:.2f}`) prior to ONNX (`opset=15`) container promotion."
    )


def build_registered_model_description(image_repo: str | None = None) -> str:
    """Return a concise Registered Model description using the configured container repository."""
    repo = image_repo or os.environ.get("IMAGE_NAME", "donegal-mica-api")
    mm = detect_major_minor()
    return (
        f"Model-baked ONNX (`opset=15`) `RandomForestRegressor` packaged into `{repo}:v{mm}.<N>-g<sha7>` "
        f"and promoted across Kubernetes `testing` (`@testing`) and `production` (`@production`) via ArgoCD GitOps."
    )


def build_model_version_description(
    release_tag: str,
    r2: float,
    rmse: float,
    onnx_sha: str,
) -> str:
    """Return a clean one-line summary for an individual MLflow Model Version."""
    return f"{release_tag} — Holdout R²={r2:.4f}, RMSE={rmse:.4f} (ONNX SHA-256: {onnx_sha[:12]})"


# ==============================================================================
# 3. Diagnostic Matplotlib Figures & Run Overview Markdown Card
# ==============================================================================
def create_feature_importance_figure(feature_names: list[str], importances: np.ndarray) -> plt.Figure:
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


def create_diagnostics_figure(y_true: np.ndarray, y_pred: np.ndarray, r2: float, rmse: float) -> plt.Figure:
    """Build a 2-panel Actual vs. Predicted and Residuals vs. Predicted diagnostic figure."""
    residuals = y_true - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)

    ax1.scatter(y_true, y_pred, alpha=0.72, color="#0ea5e9", edgecolors="#0369a1", s=36)
    ax1.plot([0, 10], [0, 10], linestyle="--", color="#ef4444", linewidth=1.5, label="Ideal (y = x)")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_xlabel("Actual Mica Risk Score (0-10)")
    ax1.set_ylabel("Predicted Mica Risk Score (0-10)")
    ax1.set_title(f"Holdout Actual vs. Predicted (R² = {r2:.4f}, RMSE = {rmse:.4f})")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.scatter(y_pred, residuals, alpha=0.72, color="#10b981", edgecolors="#047857", s=36)
    ax2.axhline(0.0, linestyle="--", color="#ef4444", linewidth=1.5)
    ax2.set_xlim(0, 10)
    ax2.set_xlabel("Predicted Mica Risk Score (0-10)")
    ax2.set_ylabel("Residual (Actual - Predicted)")
    ax2.set_title("Holdout Residuals vs. Predicted Values")
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig


def build_run_markdown_card(
    release_tag: str,
    container_image: str,
    git_sha: str,
    dataset_sha: str,
    onnx_sha: str,
    r2: float,
    rmse: float,
    cv_r2_mean: float,
    cv_r2_std: float,
    min_r2: float = 0.80,
    trigger_reason: str = "ci_or_manual",
    gate_passed: bool = True,
) -> str:
    """Generate a concise, table-free executive summary rendered on the MLflow Run Overview tab."""
    status_badge = "PASSED" if gate_passed else "FAILED"
    return (
        f"### Release `{release_tag}`\n\n"
        f"- **Container Image:** `{container_image}`\n"
        f"- **Quality Gate (`R² >= {min_r2:.2f}`):** **{status_badge}** — "
        f"Holdout `R² = {r2:.4f}`, `RMSE = {rmse:.4f}`, 5-Fold CV `R² = {cv_r2_mean:.4f} ± {cv_r2_std:.4f}`\n"
        f"- **Trigger:** `{trigger_reason}`\n"
        f"- **Provenance (SHA-256):** Git `{git_sha[:7]}` · Dataset `{dataset_sha[:12]}` · ONNX `{onnx_sha[:12]}`\n"
    )
