"""Synthetic Donegal Mica Housing Risk Dataset Generator.

Generates 500 synthetic records reflecting the Donegal defective concrete blocks
(mica) timeline and injects intentional data quality defects (missing values,
out-of-range measurements, and duplicate house_id records) to exercise Stage 1
cleaning and Pandera validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_OUTPUT_PATH = Path("data/raw/mica_houses.csv")


def _sample_donegal_year_built(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """Sample construction years (1970-2024) matching the Donegal mica timeline.

    - Pre-1985: Lower housing construction volume and baseline risk
    - 1990s-2008: Boom construction era peaking around 2004
    - Post-2020: Tighter quarry regulation era
    """
    years = np.arange(1970, 2025)
    # Mixture distribution: mild baseline across all years + boom peak around 2004
    boom_weights = np.exp(-0.5 * ((years - 2004) / 7.5) ** 2)
    post_boom_weights = 0.25 * np.exp(-0.5 * ((years - 2018) / 5.0) ** 2)
    baseline_weights = np.full_like(years, 0.12, dtype=float)
    probs = boom_weights + post_boom_weights + baseline_weights
    probs = probs / probs.sum()
    return rng.choice(years, size=n_samples, replace=True, p=probs)


def _timeline_era_multiplier(year_built: np.ndarray) -> np.ndarray:
    """Compute timeline risk curve: low pre-1985, rising in 1990s, peaking ~2004, tailing off post-2020."""
    peak_curve = np.exp(-0.5 * ((year_built - 2004.0) / 7.0) ** 2)
    shoulder_curve = 0.35 * np.exp(-0.5 * ((year_built - 1996.0) / 5.5) ** 2)
    era_factor = np.clip(peak_curve + shoulder_curve, 0.02, 1.0)
    # Extra reduction for pre-1985 and post-2020 builds
    era_factor = np.where(year_built < 1985, era_factor * 0.25, era_factor)
    era_factor = np.where(year_built > 2020, era_factor * 0.20, era_factor)
    return np.clip(era_factor, 0.0, 1.0)


def generate_mica_dataset(
    n_houses: int = 500,
    seed: int = 42,
    inject_defects: bool = True,
) -> pd.DataFrame:
    """Generate synthetic Donegal Mica dataset with optional dirty-data defects."""
    rng = np.random.default_rng(seed)

    house_id = np.arange(1, n_houses + 1, dtype=int)
    year_built = _sample_donegal_year_built(rng, n_houses)
    era_factor = _timeline_era_multiplier(year_built)

    # Supplier risk is correlated with the boom era + quarry variability
    supplier_risk = np.clip(
        0.55 * era_factor + 0.45 * rng.beta(1.8, 2.0, size=n_houses),
        0.0,
        1.0,
    )

    # Distance to high-risk quarry zone in km (0 to 80 km, e.g., Inishowen / Letterkenny)
    distance_to_risk_zone_km = np.clip(
        rng.gamma(shape=2.0, scale=12.0, size=n_houses),
        0.0,
        80.0,
    )
    proximity_factor = np.exp(-distance_to_risk_zone_km / 28.0)

    # Environmental weathering factors: Atlantic rainfall index (0-1) & coastal distance (0-50 km)
    distance_to_coast_km = np.clip(
        rng.exponential(scale=12.0, size=n_houses),
        0.0,
        50.0,
    )
    coastal_factor = np.exp(-distance_to_coast_km / 22.0)
    rainfall_index = np.clip(
        0.55 + 0.30 * coastal_factor + rng.normal(0.0, 0.12, size=n_houses),
        0.0,
        1.0,
    )

    # Unobservable latent mica content / mineralogical exposure (0 to 1)
    # IMPORTANT: Must be dropped before model training to prevent target leakage!
    latent_exposure = np.clip(
        0.48 * era_factor
        + 0.32 * supplier_risk
        + 0.20 * proximity_factor
        + rng.normal(0.0, 0.04, size=n_houses),
        0.0,
        1.0,
    )

    # Observable structural crack severity (0 to 10) driven by latent exposure & weathering
    weathering_stress = 0.65 * rainfall_index + 0.35 * coastal_factor
    crack_severity = np.clip(
        10.0
        * (
            0.62 * latent_exposure
            + 0.23 * supplier_risk * era_factor
            + 0.15 * weathering_stress
        )
        + rng.normal(0.0, 0.35, size=n_houses),
        0.0,
        10.0,
    )

    # Target: mica_risk_score (0.0 to 10.0)
    raw_score = (
        3.6 * (crack_severity / 10.0)
        + 2.4 * supplier_risk
        + 1.8 * era_factor
        + 1.3 * proximity_factor
        + 0.55 * rainfall_index
        + 0.35 * coastal_factor
        + 0.30 * latent_exposure
        + rng.normal(0.0, 0.18, size=n_houses)
    )
    mica_risk_score = np.clip(raw_score, 0.0, 10.0)

    df = pd.DataFrame(
        {
            "house_id": house_id,
            "year_built": year_built.astype(int),
            "supplier_risk": np.round(supplier_risk, 4),
            "distance_to_risk_zone_km": np.round(distance_to_risk_zone_km, 2),
            "rainfall_index": np.round(rainfall_index, 4),
            "distance_to_coast_km": np.round(distance_to_coast_km, 2),
            "latent_exposure": np.round(latent_exposure, 4),
            "crack_severity": np.round(crack_severity, 2),
            "mica_risk_score": np.round(mica_risk_score, 2),
        }
    )

    if inject_defects:
        all_indices = np.arange(n_houses)
        defect_indices = rng.choice(all_indices, size=25, replace=False)
        nan_rainfall_idx = defect_indices[:15]
        invalid_crack_idx = defect_indices[15:25]

        # 1. Inject 15 missing values into rainfall_index
        df.loc[nan_rainfall_idx, "rainfall_index"] = np.nan

        # 2. Inject 10 out-of-range (-1.0) sensor/survey errors into crack_severity
        df.loc[invalid_crack_idx, "crack_severity"] = -1.0

        # 3. Append 5 duplicate house_id records
        dup_indices = rng.choice(
            np.setdiff1d(all_indices, defect_indices),
            size=5,
            replace=False,
        )
        duplicates_df = df.iloc[dup_indices].copy()
        df = pd.concat([df, duplicates_df], ignore_index=True)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Donegal Mica raw dataset with quality defects."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output CSV path (default: data/raw/mica_houses.csv)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=500,
        help="Number of unique house records before duplicate injection (default: 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_mica_dataset(n_houses=args.rows, seed=args.seed, inject_defects=True)
    df.to_csv(args.output, index=False)

    print(
        f"[generate_data] Wrote {len(df)} total rows "
        f"({df['house_id'].nunique()} unique houses, "
        f"{df['rainfall_index'].isna().sum()} missing rainfall_index, "
        f"{(df['crack_severity'] < 0).sum()} negative crack_severity) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
