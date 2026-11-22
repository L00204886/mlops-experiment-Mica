"""Stage 4 Continuous Monitoring & Data Drift Detection with Evidently.

Compares `artifacts/reference_data.csv` against live inference logs
(`data/inference_logs.csv`) or a realistic/simulated sample (`--simulate-drift`),
generates an HTML drift report (`artifacts/drift_report.html`), outputs a JSON
summary, writes `DRIFT_DETECTED=true/false` to `$GITHUB_OUTPUT` if running in
GitHub Actions, and optionally exits with code `2` when drift exceeds the threshold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


DEFAULT_REFERENCE_PATH = Path("artifacts/reference_data.csv")
DEFAULT_CURRENT_PATH = Path("data/inference_logs.csv")
DEFAULT_REPORT_PATH = Path("artifacts/drift_report.html")

FEATURE_COLUMNS = [
    "year_built",
    "supplier_risk",
    "distance_to_risk_zone_km",
    "rainfall_index",
    "distance_to_coast_km",
    "crack_severity",
]


def generate_current_sample(
    reference_df: pd.DataFrame,
    simulate_drift: bool = False,
    n_samples: int = 120,
    seed: int = 99,
) -> pd.DataFrame:
    """Create a current feature sample from reference data, optionally injecting distribution shift."""
    rng = np.random.default_rng(seed)
    sampled = reference_df[FEATURE_COLUMNS].sample(
        n=min(n_samples, len(reference_df)),
        replace=True,
        random_state=seed,
    ).copy().reset_index(drop=True)

    if simulate_drift:
        # Simulate significant shift: newly surveyed high-risk coastal cluster with severe cracking
        sampled["year_built"] = rng.choice(np.arange(1999, 2007), size=len(sampled))
        sampled["supplier_risk"] = np.clip(
            sampled["supplier_risk"] + 0.45 + rng.normal(0.0, 0.05, size=len(sampled)),
            0.75,
            1.0,
        )
        sampled["distance_to_risk_zone_km"] = np.clip(
            sampled["distance_to_risk_zone_km"] * 0.15,
            0.5,
            10.0,
        )
        sampled["rainfall_index"] = np.clip(
            sampled["rainfall_index"] + 0.25,
            0.80,
            1.0,
        )
        sampled["distance_to_coast_km"] = np.clip(
            sampled["distance_to_coast_km"] * 0.20,
            0.2,
            6.0,
        )
        sampled["crack_severity"] = np.clip(
            sampled["crack_severity"] + 4.5,
            7.0,
            10.0,
        )
    else:
        # Slight realistic measurement jitter without distribution shift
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


def run_drift_check(
    reference_path: Path = DEFAULT_REFERENCE_PATH,
    current_path: Path | None = DEFAULT_CURRENT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    simulate_drift: bool = False,
    drift_share_threshold: float = 0.30,
) -> dict[str, Any]:
    """Compare reference vs current data using Evidently and save HTML drift report."""
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data not found at {reference_path}. Run src/train.py first."
        )

    reference_df = pd.read_csv(reference_path)[FEATURE_COLUMNS]

    current_df: pd.DataFrame | None = None
    if not simulate_drift and current_path is not None and current_path.exists():
        loaded_df = pd.read_csv(current_path)
        if len(loaded_df) >= 15 and all(col in loaded_df.columns for col in FEATURE_COLUMNS):
            current_df = loaded_df[FEATURE_COLUMNS].copy()

    if current_df is None:
        current_df = generate_current_sample(
            reference_df=reference_df,
            simulate_drift=simulate_drift,
        )

    report = Report(metrics=[DataDriftPreset(drift_share=drift_share_threshold)])
    report.run(reference_data=reference_df, current_data=current_df)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(report_path))

    report_dict = report.as_dict()
    drift_result: dict[str, Any] = {}
    for metric in report_dict.get("metrics", []):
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

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as f:
            f.write(f"DRIFT_DETECTED={'true' if dataset_drift else 'false'}\n")
            f.write(f"DRIFTED_SHARE={summary['drifted_columns_share']}\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Evidently data drift detection on Donegal Mica features."
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=DEFAULT_REFERENCE_PATH,
        help="Reference training baseline CSV (default: artifacts/reference_data.csv)",
    )
    parser.add_argument(
        "--current-csv",
        type=Path,
        default=DEFAULT_CURRENT_PATH,
        help="Current inference logs CSV (default: data/inference_logs.csv)",
    )
    parser.add_argument(
        "--report-html",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Evidently HTML report path (default: artifacts/drift_report.html)",
    )
    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Simulate drifted feature distributions to test retraining trigger",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.environ.get("DRIFT_THRESHOLD", "0.30")),
        help="Share of drifted features required to flag dataset drift (default: 0.30)",
    )
    parser.add_argument(
        "--no-exit-code",
        action="store_true",
        help="Do not exit with code 2 when drift is detected (useful for CI workflow_dispatch steps)",
    )
    args = parser.parse_args()

    summary = run_drift_check(
        reference_path=args.reference_csv,
        current_path=args.current_csv,
        report_path=args.report_html,
        simulate_drift=args.simulate_drift,
        drift_share_threshold=args.threshold,
    )

    if summary["drift_detected"] and not args.no_exit_code:
        sys.exit(2)


if __name__ == "__main__":
    main()
