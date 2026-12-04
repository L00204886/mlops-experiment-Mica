# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 1A: Synthetic Donegal Mica Housing Dataset Generator (`src/data/generate.py`).

Pipeline Role:
- Synthesizes realistic Donegal property records across the 1970-2024 construction
  timeline (modelling the 1998-2008 defective block boom peaking around ~2004).
- Includes an unobservable `latent_exposure` variable (representing laboratory core
  mica mineralogy) to generate realistic ground-truth `mica_risk_score` targets;
  Stage 1B (`src/data/clean.py`) must strip `latent_exposure` to prevent leakage.
- Deliberately injects missing values (`NaN`), invalid sensor readings (`-1.0`),
  and duplicate `house_id` rows so Stage 1B's data-cleaning pipeline is exercised.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_OUTPUT_PATH = Path("data/raw/mica_houses.csv")


# ==============================================================================
# 1. Domain Timeline & Era Risk Curves
# ==============================================================================
def _sample_donegal_year_built(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """Sample construction years (1970-2024) weighted toward the Celtic Tiger building boom.

    - Pre-1985:   Lower construction volume and low defective-aggregate prevalence
    - 1990s-2008: Rapid construction expansion peaking around 2004
    - Post-2020:  Modern builds subject to stricter I.S. 465 / quarry regulation
    """
    years = np.arange(1970, 2025)
    boom_weights = np.exp(-0.5 * ((years - 2004) / 7.5) ** 2)
    post_boom_weights = 0.25 * np.exp(-0.5 * ((years - 2018) / 5.0) ** 2)
    baseline_weights = np.full_like(years, 0.12, dtype=float)

    probs = boom_weights + post_boom_weights + baseline_weights
    probs = probs / probs.sum()
    return rng.choice(years, size=n_samples, replace=True, p=probs)


def _timeline_era_multiplier(year_built: np.ndarray) -> np.ndarray:
    """Map construction year to a normalized [0.0, 1.0] defective-block era risk multiplier."""
    peak_curve = np.exp(-0.5 * ((year_built - 2004.0) / 7.0) ** 2)
    shoulder_curve = 0.35 * np.exp(-0.5 * ((year_built - 1996.0) / 5.5) ** 2)
    era_factor = np.clip(peak_curve + shoulder_curve, 0.02, 1.0)

    # Dampen risk sharply for pre-1985 legacy stock and post-2020 regulated builds
    era_factor = np.where(year_built < 1985, era_factor * 0.25, era_factor)
    era_factor = np.where(year_built > 2020, era_factor * 0.20, era_factor)
    return np.clip(era_factor, 0.0, 1.0)


# ==============================================================================
# 2. Synthetic Feature Generation & Dirty-Data Defect Injection
# ==============================================================================
def generate_mica_dataset(
    n_houses: int = 500,
    seed: int = 42,
    inject_defects: bool = True,
    drift_cohort: int = 0,
) -> pd.DataFrame:
    """Generate `n_houses` Donegal property records plus an optional newly surveyed coastal drift cohort."""
    rng = np.random.default_rng(seed)

    house_id = np.arange(1, n_houses + 1, dtype=int)
    year_built = _sample_donegal_year_built(rng, n_houses)
    era_factor = _timeline_era_multiplier(year_built)

    # Quarry/supplier risk correlates with the boom era plus random supplier variance
    supplier_risk = np.clip(
        0.55 * era_factor + 0.45 * rng.beta(1.8, 2.0, size=n_houses),
        0.0,
        1.0,
    )

    # Geodesic distance (km) from high-risk quarry clusters (e.g., Inishowen / Letterkenny)
    distance_to_risk_zone_km = np.clip(
        rng.gamma(shape=2.0, scale=12.0, size=n_houses),
        0.0,
        80.0,
    )

    # Atlantic coastal exposure: properties closer to the coast experience higher driving rain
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

    # When drift triggers retraining, append newly surveyed 1999-2006 coastal properties
    # so `clean_mica.csv` gets a new SHA-256 and `model.onnx` + `reference_data.csv` adapt.
    if drift_cohort > 0:
        c_rng = np.random.default_rng(seed + 1000 + drift_cohort)
        c_ids = np.arange(n_houses + 1, n_houses + drift_cohort + 1, dtype=int)
        c_years = c_rng.integers(1999, 2007, size=drift_cohort)
        c_supplier = np.clip(c_rng.uniform(0.78, 0.99, size=drift_cohort), 0.0, 1.0)
        c_dist_zone = np.clip(c_rng.uniform(0.8, 9.5, size=drift_cohort), 0.0, 80.0)
        c_dist_coast = np.clip(c_rng.uniform(0.4, 5.5, size=drift_cohort), 0.0, 50.0)
        c_rain = np.clip(c_rng.uniform(0.80, 0.98, size=drift_cohort), 0.0, 1.0)

        house_id = np.concatenate([house_id, c_ids])
        year_built = np.concatenate([year_built, c_years])
        era_factor = _timeline_era_multiplier(year_built)
        supplier_risk = np.concatenate([supplier_risk, c_supplier])
        distance_to_risk_zone_km = np.concatenate([distance_to_risk_zone_km, c_dist_zone])
        distance_to_coast_km = np.concatenate([distance_to_coast_km, c_dist_coast])
        rainfall_index = np.concatenate([rainfall_index, c_rain])
        coastal_factor = np.exp(-distance_to_coast_km / 22.0)

    total_rows = len(house_id)
    proximity_factor = np.exp(-distance_to_risk_zone_km / 28.0)

    # Unobservable laboratory mineralogical mica content (0-1).
    # NOTE: Kept in raw CSV to simulate a real upstream export, then explicitly dropped
    # in `src/data/clean.py` so the model never trains on target-leaking features.
    latent_exposure = np.clip(
        0.48 * era_factor
        + 0.32 * supplier_risk
        + 0.20 * proximity_factor
        + rng.normal(0.0, 0.04, size=total_rows),
        0.0,
        1.0,
    )

    # Observable exterior/interior crack severity (0-10) driven by mica content + weathering
    weathering_stress = 0.65 * rainfall_index + 0.35 * coastal_factor
    crack_severity = np.clip(
        10.0
        * (
            0.62 * latent_exposure
            + 0.23 * supplier_risk * era_factor
            + 0.15 * weathering_stress
        )
        + rng.normal(0.0, 0.35, size=total_rows),
        0.0,
        10.0,
    )

    # Ground-truth structural risk target (0.0 to 10.0)
    raw_score = (
        3.6 * (crack_severity / 10.0)
        + 2.4 * supplier_risk
        + 1.8 * era_factor
        + 1.3 * proximity_factor
        + 0.55 * rainfall_index
        + 0.35 * coastal_factor
        + 0.30 * latent_exposure
        + rng.normal(0.0, 0.18, size=total_rows)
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

    # Inject realistic ingestion defects so Stage 1B cleaning & imputation are verifiable
    if inject_defects:
        all_indices = np.arange(total_rows)
        defect_indices = rng.choice(all_indices, size=25, replace=False)

        # Defect 1: Missing weather-station readings (NaN)
        df.loc[defect_indices[:15], "rainfall_index"] = np.nan

        # Defect 2: Out-of-bounds survey placeholder values (-1.0)
        df.loc[defect_indices[15:25], "crack_severity"] = -1.0

        # Defect 3: Duplicate property submissions (same house_id)
        dup_indices = rng.choice(
            np.setdiff1d(all_indices, defect_indices),
            size=5,
            replace=False,
        )
        df = pd.concat([df, df.iloc[dup_indices].copy()], ignore_index=True)

    return df


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Donegal Mica raw dataset with quality defects."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drift-cohort",
        type=int,
        default=0,
        help="Optional count of newly surveyed 1999-2006 coastal properties appended on drift retrain",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_mica_dataset(
        n_houses=args.rows,
        seed=args.seed,
        inject_defects=True,
        drift_cohort=args.drift_cohort,
    )
    df.to_csv(args.output, index=False)

    print(
        f"[data.generate] Wrote {len(df)} total rows "
        f"({df['house_id'].nunique()} unique houses, drift_cohort={args.drift_cohort}, "
        f"{df['rainfall_index'].isna().sum()} missing rainfall_index, "
        f"{(df['crack_severity'] < 0).sum()} negative crack_severity) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
