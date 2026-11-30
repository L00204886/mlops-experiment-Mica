# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 1B: Data Cleaning, Target-Leakage Removal & Pandera Validation (`src/data/clean.py`).

Pipeline Role:
- Consumes dirty raw survey records (`data/raw/mica_houses.csv`) from Stage 1A.
- Deduplicates repeat `house_id` submissions, masks out-of-bounds sensor errors (`-1.0`),
  and imputes missing numeric values using robust column medians.
- Strips `house_id` (non-predictive identifier) and `latent_exposure` (unobservable
  laboratory core-sample mica content) to prevent target leakage during Stage 2 training.
- Enforces a strict `pandera` schema contract (`CLEAN_MICA_SCHEMA`) and emits a
  deterministic SHA-256 dataset hash logged into MLflow for full data lineage.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from src.common.domain import FEATURE_COLUMNS, TARGET_COLUMN


DEFAULT_RAW_PATH = Path("data/raw/mica_houses.csv")
DEFAULT_CLEAN_PATH = Path("data/processed/clean_mica.csv")

# Columns that MUST never reach model training:
# - `house_id`:        Row identifier with no physical causal relationship
# - `latent_exposure`: Unobservable lab mica mineralogy (would leak ground-truth risk)
LEAKAGE_AND_ID_COLUMNS = ["house_id", "latent_exposure"]


# ==============================================================================
# 1. Pandera Data Contract (`strict=True` rejects any unexpected/uncleaned columns)
# ==============================================================================
CLEAN_MICA_SCHEMA = DataFrameSchema(
    columns={
        "year_built": Column(int, checks=[Check.in_range(1970, 2024)], nullable=False, coerce=True),
        "supplier_risk": Column(float, checks=[Check.in_range(0.0, 1.0)], nullable=False, coerce=True),
        "distance_to_risk_zone_km": Column(float, checks=[Check.in_range(0.0, 80.0)], nullable=False, coerce=True),
        "rainfall_index": Column(float, checks=[Check.in_range(0.0, 1.0)], nullable=False, coerce=True),
        "distance_to_coast_km": Column(float, checks=[Check.in_range(0.0, 50.0)], nullable=False, coerce=True),
        "crack_severity": Column(float, checks=[Check.in_range(0.0, 10.0)], nullable=False, coerce=True),
        "mica_risk_score": Column(float, checks=[Check.in_range(0.0, 10.0)], nullable=False, coerce=True),
    },
    strict=True,
    coerce=True,
)


# ==============================================================================
# 2. Cleaning, Imputation & Lineage Hashing
# ==============================================================================
def compute_dataset_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint over the normalized CSV bytes."""
    csv_bytes = df.to_csv(index=False, float_format="%.4f").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def clean_and_validate(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, repair invalid readings, impute medians, drop leakage, and validate."""
    df = raw_df.copy()

    # Step 1: Deduplicate repeat property submissions by keeping the first `house_id`
    if "house_id" in df.columns:
        df = df.drop_duplicates(subset=["house_id"], keep="first").reset_index(drop=True)

    # Step 2: Convert out-of-range `crack_severity` placeholders (e.g., -1.0) to NaN
    # so they are handled uniformly by median imputation in Step 3
    invalid_crack_mask = (df["crack_severity"] < 0.0) | (df["crack_severity"] > 10.0)
    df.loc[invalid_crack_mask, "crack_severity"] = np.nan

    # Step 3: Impute missing values with column medians (robust to skewed coastal outliers)
    for col in ("crack_severity", "rainfall_index"):
        median_val = float(df[col].median(skipna=True))
        df[col] = df[col].fillna(round(median_val, 4))

    # Step 4: Drop identifier and target-leakage columns prior to schema validation
    cols_to_drop = [col for col in LEAKAGE_AND_ID_COLUMNS if col in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Step 5: Enforce canonical column order (`6 features + target`) and Pandera contract
    ordered_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    return CLEAN_MICA_SCHEMA.validate(df[ordered_cols], lazy=True)


def run_cleaning_pipeline(
    raw_path: Path = DEFAULT_RAW_PATH,
    clean_path: Path = DEFAULT_CLEAN_PATH,
) -> tuple[pd.DataFrame, str]:
    """Execute Stage 1B end-to-end: read raw CSV -> clean & validate -> write processed CSV."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run src/data/generate.py first."
        )

    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_and_validate(raw_df)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(clean_path, index=False)

    dataset_sha = compute_dataset_sha256(cleaned_df)
    print(f"[data.clean] Cleaned {len(raw_df)} raw rows -> {len(cleaned_df)} validated rows.")
    print(f"[data.clean] Saved processed dataset to {clean_path}")
    print(f"[data.clean] Dataset SHA-256 lineage hash: {dataset_sha}")
    return cleaned_df, dataset_sha


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and validate Donegal Mica housing dataset with Pandera."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_PATH)
    args = parser.parse_args()
    run_cleaning_pipeline(raw_path=args.input, clean_path=args.output)


if __name__ == "__main__":
    main()
