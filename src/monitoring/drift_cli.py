# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 4: Continuous Data Drift Monitoring with Evidently (`src/monitoring/drift_cli.py`).

Purpose & Context:
    Provides an offline and CI verification report (`artifacts/drift_report.html`) comparing
    training baseline distributions (`reference_data.csv`) against either live organic inference
    logs or a synthetic drift cohort (`--simulate-drift`).

Why It Exists:
    Complements the real-time NumPy KS exporter in `metrics.py` with rich visual HTML
    distribution diagnostics via Evidently (`DataDriftPreset`) during `make drift-check` /
    `pytest` without bloating the slim runtime serving container.

Inputs, Outputs & Dependencies:
    - Inputs: `--reference-csv`, `--current-csv`, `--threshold`, `--simulate-drift`, `--no-exit-code`,
      and `DRIFT_*` env vars.
    - Outputs: HTML report (`--report-html`), stdout JSON summary, and exit code `2` on actionable
      drift unless `--no-exit-code` is passed.
    - Dependencies: `numpy`, `pandas`, `evidently`, `src.common.domain`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.common.domain import FEATURE_COLUMNS, drift_settings


DEFAULT_REFERENCE_PATH = Path("artifacts/reference_data.csv")
DEFAULT_CURRENT_PATH = Path("data/inference_logs.csv")
DEFAULT_REPORT_PATH = Path("artifacts/drift_report.html")


# ==============================================================================
# 1. Synthetic / Fallback Traffic Window Generator
# ==============================================================================
def generate_current_sample(
    reference_df: pd.DataFrame,
    simulate_drift: bool = False,
    n_samples: int | None = None,
    seed: int = 99,
) -> pd.DataFrame:
    """Synthesize a fallback inference window when live logs are absent or `--simulate-drift` is enabled.

    Args:
        reference_df: Baseline DataFrame containing `FEATURE_COLUMNS`.
        simulate_drift: When `True`, injects a 1999-2006 coastal property surge shifting all
            6 features; when `False`, resamples baseline rows with minor Gaussian noise.
        n_samples: Row count to sample (defaults to `drift_settings().window_size`).
        seed: Reproducible sampling seed.

    Returns:
        Synthetic inference DataFrame strictly ordered by `FEATURE_COLUMNS`.
    """
    rng = np.random.default_rng(seed)
    if n_samples is None:
        n_samples = drift_settings().window_size
    sampled = (
        reference_df[FEATURE_COLUMNS]
        .sample(n=min(n_samples, len(reference_df)), replace=True, random_state=seed)
        .copy()
        .reset_index(drop=True)
    )

    if simulate_drift:
        sampled["year_built"] = rng.choice(np.arange(1999, 2007), size=len(sampled))
        sampled["supplier_risk"] = np.clip(
            sampled["supplier_risk"] + 0.45 + rng.normal(0.0, 0.05, size=len(sampled)),
            0.75,
            1.0,
        )
        sampled["distance_to_risk_zone_km"] = np.clip(
            sampled["distance_to_risk_zone_km"] * 0.15, 0.5, 10.0
        )
        sampled["rainfall_index"] = np.clip(sampled["rainfall_index"] + 0.25, 0.80, 1.0)
        sampled["distance_to_coast_km"] = np.clip(
            sampled["distance_to_coast_km"] * 0.20, 0.2, 6.0
        )
        sampled["crack_severity"] = np.clip(sampled["crack_severity"] + 4.5, 7.0, 10.0)
    else:
        sampled["rainfall_index"] = np.clip(
            sampled["rainfall_index"] + rng.normal(0.0, 0.01, size=len(sampled)),
            0.0,
            1.0,
        )
        sampled["crack_severity"] = np.clip(
            sampled["crack_severity"] + rng.normal(0.0, 0.05, size=len(sampled)),
            0.0,
            10.0,
        )

    return sampled[FEATURE_COLUMNS]


# ==============================================================================
# 2. Evidently DataDriftPreset Evaluation & CI Output Export
# ==============================================================================
def run_drift_check(
    reference_path: Path = DEFAULT_REFERENCE_PATH,
    current_path: Path | None = DEFAULT_CURRENT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    simulate_drift: bool = False,
    drift_share_threshold: float = 0.30,
) -> dict[str, Any]:
    """Run Evidently `DataDriftPreset` comparison and persist HTML diagnostic report.

    Prefers organic traffic within the `lookback_days` rolling window when at least
    `min_samples` rows exist cleanly; otherwise falls back to `generate_current_sample()`.

    Args:
        reference_path: Training baseline CSV (`artifacts/reference_data.csv`).
        current_path: Optional logged inference CSV (`data/inference_logs.csv`).
        report_path: Destination HTML report path (`artifacts/drift_report.html`).
        simulate_drift: Force synthetic drifted cohort even if live logs are present.
        drift_share_threshold: Fraction of features required to trigger `drift_detected`.

    Returns:
        Summary dictionary containing `drift_detected`, column shares, and `report_path`.

    Raises:
        FileNotFoundError: When `reference_path` does not exist yet.
    """
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data not found at {reference_path}. Run src/training/train.py first."
        )

    reference_df = pd.read_csv(reference_path)[FEATURE_COLUMNS]

    # Prefer real logged production traffic within the rolling lookback window when >= DRIFT_MIN_SAMPLES exist;
    # otherwise fall back to `generate_current_sample()`.
    current_df: pd.DataFrame | None = None
    cfg = drift_settings()
    if not simulate_drift and current_path is not None and current_path.exists():
        loaded_df = pd.read_csv(current_path)
        if "timestamp_utc" in loaded_df.columns and cfg.lookback_days > 0:
            ts_col = pd.to_datetime(loaded_df["timestamp_utc"], utc=True, errors="coerce")
            cutoff = datetime.now(timezone.utc) - timedelta(days=cfg.lookback_days)
            loaded_df = loaded_df[ts_col.isna() | (ts_col >= cutoff)]
        if len(loaded_df) >= cfg.min_samples and all(col in loaded_df.columns for col in FEATURE_COLUMNS):
            current_df = loaded_df[FEATURE_COLUMNS].tail(cfg.window_size).copy()

    if current_df is None:
        current_df = generate_current_sample(
            reference_df=reference_df,
            simulate_drift=simulate_drift,
        )

    # Run Evidently statistical drift suite and persist HTML artifact
    report = Report(metrics=[DataDriftPreset(drift_share=drift_share_threshold)])
    report.run(reference_data=reference_df, current_data=current_df)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(report_path))

    # Extract dataset-level drift summary from Evidently's structured dictionary
    drift_result: dict[str, Any] = {}
    for metric in report.as_dict().get("metrics", []):
        res = metric.get("result", {})
        if "dataset_drift" in res and "share_of_drifted_columns" in res:
            drift_result = res
            break

    drifted_columns_share = float(drift_result.get("share_of_drifted_columns", 0.0))
    number_of_drifted_columns = int(drift_result.get("number_of_drifted_columns", 0))
    dataset_drift = bool(
        drift_result.get("dataset_drift", False)
        or drifted_columns_share >= drift_share_threshold
    )

    summary = {
        "drift_detected": dataset_drift,
        "drifted_columns_share": round(drifted_columns_share, 4),
        "number_of_drifted_columns": number_of_drifted_columns,
        "total_columns": len(FEATURE_COLUMNS),
        "threshold": drift_share_threshold,
        "simulate_drift": simulate_drift,
        "report_path": str(report_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================
def main() -> None:
    """CLI entrypoint parsing drift arguments, generating HTML output, and returning exit code 2 on drift."""
    parser = argparse.ArgumentParser(
        description="Run Evidently data drift detection on Donegal Mica features."
    )
    parser.add_argument("--reference-csv", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--current-csv", type=Path, default=DEFAULT_CURRENT_PATH)
    parser.add_argument("--report-html", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--simulate-drift", action="store_true")
    parser.add_argument(
        "--threshold",
        type=float,
        default=drift_settings().threshold,
    )
    parser.add_argument("--no-exit-code", action="store_true")
    args = parser.parse_args()

    summary = run_drift_check(
        reference_path=args.reference_csv,
        current_path=args.current_csv,
        report_path=args.report_html,
        simulate_drift=args.simulate_drift,
        drift_share_threshold=args.threshold,
    )

    # Exit code 2 signals actionable drift to standalone cron/shell callers
    if summary["drift_detected"] and not args.no_exit_code:
        sys.exit(2)


if __name__ == "__main__":
    main()
