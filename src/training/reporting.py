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
import numpy as np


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
