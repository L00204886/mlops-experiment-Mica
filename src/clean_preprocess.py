"""Stage 1 Data Cleaning, Leakage Removal, and Pandera Contract Validation.

Reads `data/raw/mica_houses.csv`, deduplicates by `house_id`, repairs invalid
`crack_severity` records, imputes missing numeric values with column medians,
removes `house_id` and `latent_exposure` to prevent target leakage, validates
the cleaned DataFrame with Pandera, and writes `data/processed/clean_mica.csv`
along with a deterministic SHA-256 dataset lineage hash.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema


DEFAULT_RAW_PATH = Path("data/raw/mica_houses.csv")
DEFAULT_CLEAN_PATH = Path("data/processed/clean_mica.csv")

LEAKAGE_AND_ID_COLUMNS = ["house_id", "latent_exposure"]

FEATURE_COLUMNS = [
    "year_built",
    "supplier_risk",
    "distance_to_risk_zone_km",
    "rainfall_index",
    "distance_to_coast_km",
    "crack_severity",
]
TARGET_COLUMN = "mica_risk_score"

CLEAN_MICA_SCHEMA = DataFrameSchema(
    columns={
        "year_built": Column(
            int,
            checks=[Check.in_range(1970, 2024)],
            nullable=False,
            coerce=True,
        ),
        "supplier_risk": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False,
            coerce=True,
        ),
        "distance_to_risk_zone_km": Column(
            float,
            checks=[Check.in_range(0.0, 80.0)],
            nullable=False,
            coerce=True,
        ),
        "rainfall_index": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False,
            coerce=True,
        ),
        "distance_to_coast_km": Column(
            float,
            checks=[Check.in_range(0.0, 50.0)],
            nullable=False,
            coerce=True,
        ),
        "crack_severity": Column(
            float,
            checks=[Check.in_range(0.0, 10.0)],
            nullable=False,
            coerce=True,
        ),
        "mica_risk_score": Column(
            float,
            checks=[Check.in_range(0.0, 10.0)],
            nullable=False,
            coerce=True,
        ),
    },
    strict=True,
    coerce=True,
)


def compute_dataset_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 lineage hash over the cleaned CSV content."""
    csv_bytes = df.to_csv(index=False, float_format="%.4f").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def clean_and_validate(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Donegal Mica housing data, remove leakage columns, and validate schema."""
    df = raw_df.copy()

    # 1. Deduplicate by house_id keeping first occurrence
    if "house_id" in df.columns:
        df = df.drop_duplicates(subset=["house_id"], keep="first").reset_index(drop=True)

    # 2. Mask out-of-range crack_severity (< 0 or > 10) to NaN
    invalid_crack_mask = (df["crack_severity"] < 0.0) | (df["crack_severity"] > 10.0)
    df.loc[invalid_crack_mask, "crack_severity"] = np.nan

    # 3. Impute missing crack_severity and rainfall_index using column medians
    for col in ["crack_severity", "rainfall_index"]:
        median_val = float(df[col].median(skipna=True))
        df[col] = df[col].fillna(round(median_val, 4))

    # 4. Drop identifier and unobservable leakage column
    cols_to_drop = [col for col in LEAKAGE_AND_ID_COLUMNS if col in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Ensure deterministic column order
    ordered_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    df = df[ordered_cols]

    # 5. Enforce Pandera DataFrame contract
    validated_df = CLEAN_MICA_SCHEMA.validate(df, lazy=True)
    return validated_df


def run_cleaning_pipeline(
    raw_path: Path = DEFAULT_RAW_PATH,
    clean_path: Path = DEFAULT_CLEAN_PATH,
) -> tuple[pd.DataFrame, str]:
    """Read raw CSV, run cleaning + validation, save processed CSV, and return (df, sha256)."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}. Run src/generate_data.py first.")

    raw_df = pd.read_csv(raw_path)
    cleaned_df = clean_and_validate(raw_df)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(clean_path, index=False)

    dataset_sha = compute_dataset_sha256(cleaned_df)
    print(
        f"[clean_preprocess] Cleaned {len(raw_df)} raw rows -> {len(cleaned_df)} validated rows."
    )
    print(f"[clean_preprocess] Saved processed dataset to {clean_path}")
    print(f"[clean_preprocess] Dataset SHA-256 lineage hash: {dataset_sha}")
    return cleaned_df, dataset_sha


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and validate Donegal Mica housing dataset with Pandera."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Input raw CSV path (default: data/raw/mica_houses.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CLEAN_PATH,
        help="Output cleaned CSV path (default: data/processed/clean_mica.csv)",
    )
    args = parser.parse_args()
    run_cleaning_pipeline(raw_path=args.input, clean_path=args.output)


if __name__ == "__main__":
    main()
