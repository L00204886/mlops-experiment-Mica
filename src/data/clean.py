# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 1B: Data Cleaning, Target-Leakage Removal & Pandera Validation (`src/data/clean.py`).

Purpose & Context:
    Consumes raw Donegal survey records (`data/raw/mica_houses.csv`) produced by Stage 1A,
    repairs deliberate data defects, removes non-predictive or target-leaking columns, validates
    the contract via Pandera, and emits `data/processed/clean_mica.csv`.

Why It Exists:
    Enforces strict data hygiene and schema guarantees before Stage 2 (`train.py`) trains on
    the dataset—ensuring `house_id` and `latent_exposure` cannot leak into `model.onnx` and
    producing a deterministic dataset SHA-256 for MLflow lineage tracking.

Inputs, Outputs & Dependencies:
    - Inputs: Raw CSV `--input` (`data/raw/mica_houses.csv`).
    - Outputs: Validated CSV `--output` (`data/processed/clean_mica.csv`) + stdout SHA-256 hash.
    - Dependencies: `numpy`, `pandas`, `pandera.pandas`, `src.common.domain`.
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
    """Compute a deterministic SHA-256 fingerprint over normalized CSV bytes.

    Formatting floats to 4 decimal places stabilizes hashes across minor platform
    floating-point serialization differences.

    Args:
        df: Cleaned and column-ordered DataFrame.

    Returns:
        64-character hexadecimal SHA-256 digest.
    """
    csv_bytes = df.to_csv(index=False, float_format="%.4f").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def clean_and_validate(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw survey data, strip leakage columns, and validate against `CLEAN_MICA_SCHEMA`.

    Args:
        raw_df: Raw DataFrame loaded from `data/raw/mica_houses.csv`.

    Returns:
        Validated DataFrame containing strictly `FEATURE_COLUMNS + [TARGET_COLUMN]` in order.

    Raises:
        pandera.errors.SchemaErrors: When any row violates physical domain bounds (`lazy=True`).
    """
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
    """Execute Stage 1B end-to-end: read raw CSV, clean & validate, and write processed CSV.

    Args:
        raw_path: Source path for uncleaned survey records.
        clean_path: Destination path for Pandera-validated CSV.

    Returns:
        Tuple of `(cleaned_df, dataset_sha)` where `dataset_sha` is the deterministic digest.

    Raises:
        FileNotFoundError: If `raw_path` has not been generated by Stage 1A yet.
    """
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
    """CLI entrypoint parsing `--input` / `--output` paths and running Stage 1B cleaning."""
    parser = argparse.ArgumentParser(
        description="Clean and validate Donegal Mica housing dataset with Pandera."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_PATH)
    args = parser.parse_args()
    run_cleaning_pipeline(raw_path=args.input, clean_path=args.output)


if __name__ == "__main__":
    main()
