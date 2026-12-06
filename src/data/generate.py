# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 1A: Synthetic Donegal Mica Housing Dataset Generator (`src/data/generate.py`).

Purpose & Context:
    Generates realistic Donegal residential housing records (`data/raw/mica_houses.csv`)
    and ingestion provenance (`data/raw/ingestion_metadata.json`) as Stage 1A of the CI/CT
    data pipeline (`1-ingest-clean.yml` / `make ingest-clean`).

Why It Exists:
    Simulates real-world upstream data acquisition including temporal boom effects (~2004),
    deliberate raw data defects (`NaN`, `-1.0`, duplicate `house_id`), an unobservable
    target-leaking feature (`latent_exposure`) that Stage 1B (`clean.py`) must strip, and
    closed-loop harvesting of organic drifted production requests labeled by an I.S. 465 oracle.

Inputs, Outputs & Dependencies:
    - Inputs: CLI args (`--rows`, `--seed`, `--drift-cohort`, `--ingest-live-logs`, `--max-live-rows`),
      optional live `GET /logs/recent` HTTP calls across production pods, env vars (`PRODUCTION_NAMESPACE`,
      `APP_NAME`, `APP_HOST`, `INGRESS_HTTPS_PORT`, `DRIFT_WINDOW_SIZE`).
    - Outputs: Raw CSV (`--output`) and companion `ingestion_metadata.json`.
    - Dependencies: `numpy`, `pandas`, `src.common.domain`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.common.domain import (
    FEATURE_BOUNDS,
    FEATURE_ORDER,
    build_local_ssl_context,
    resolve_headless_pod_ips,
)


DEFAULT_OUTPUT_PATH = Path("data/raw/mica_houses.csv")
DEFAULT_METADATA_FILENAME = "ingestion_metadata.json"


# ==============================================================================
# 1. Domain Timeline & Era Risk Curves
# ==============================================================================
def _sample_donegal_year_built(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """Sample construction years (1970-2024) weighted toward the Celtic Tiger building boom.

    Models historical Donegal housing volume using two Gaussian peaks around 2004 and 2018
    plus a uniform baseline:
    - Pre-1985:   Lower construction volume and low defective-aggregate prevalence.
    - 1990s-2008: Rapid construction expansion peaking around 2004.
    - Post-2020:  Modern builds subject to stricter I.S. 465 / quarry regulation.

    Args:
        rng: NumPy random generator for reproducible sampling.
        n_samples: Number of property years to draw.

    Returns:
        Integer NumPy array of shape `(n_samples,)` containing construction years.
    """
    years = np.arange(1970, 2025)
    boom_weights = np.exp(-0.5 * ((years - 2004) / 7.5) ** 2)
    post_boom_weights = 0.25 * np.exp(-0.5 * ((years - 2018) / 5.0) ** 2)
    baseline_weights = np.full_like(years, 0.12, dtype=float)

    probs = boom_weights + post_boom_weights + baseline_weights
    probs = probs / probs.sum()
    return rng.choice(years, size=n_samples, replace=True, p=probs)


def _timeline_era_multiplier(year_built: np.ndarray) -> np.ndarray:
    """Map construction year to a normalized [0.0, 1.0] defective-block era risk multiplier.

    Args:
        year_built: Numeric array of construction years.

    Returns:
        Normalized risk multiplier clipped to `[0.0, 1.0]`.
    """
    peak_curve = np.exp(-0.5 * ((year_built - 2004.0) / 7.0) ** 2)
    shoulder_curve = 0.35 * np.exp(-0.5 * ((year_built - 1996.0) / 5.5) ** 2)
    era_factor = np.clip(peak_curve + shoulder_curve, 0.02, 1.0)

    # Dampen risk sharply for pre-1985 legacy stock and post-2020 regulated builds
    era_factor = np.where(year_built < 1985, era_factor * 0.25, era_factor)
    era_factor = np.where(year_built > 2020, era_factor * 0.20, era_factor)
    return np.clip(era_factor, 0.0, 1.0)


def _latent_exposure(
    rng: np.random.Generator,
    era: np.ndarray,
    supplier: np.ndarray,
    proximity: np.ndarray,
) -> np.ndarray:
    """Compute unobservable lab mica mineralogy content (`[0.0, 1.0]`).

    Included in raw CSV to simulate an upstream lab export; `clean.py` strips it before
    training so the model never exploits unobservable target-leaking features.

    Args:
        rng: NumPy RNG for Gaussian measurement noise.
        era: Era risk multiplier array.
        supplier: Quarry supplier risk array.
        proximity: Exponential quarry proximity factor array.

    Returns:
        Array of latent exposure intensities clipped to `[0.0, 1.0]`.
    """
    return np.clip(
        0.48 * era
        + 0.32 * supplier
        + 0.20 * proximity
        + rng.normal(0.0, 0.04, size=len(era)),
        0.0,
        1.0,
    )


def _oracle_risk_score(
    rng: np.random.Generator,
    crack: np.ndarray,
    supplier: np.ndarray,
    era: np.ndarray,
    proximity: np.ndarray,
    rain: np.ndarray,
    coastal: np.ndarray,
    latent: np.ndarray,
) -> np.ndarray:
    """Compute I.S. 465 ground-truth `mica_risk_score` (0.0-10.0) across features.

    Shared by both synthetic records and harvested `/logs/recent` organic feature vectors
    so live retraining never suffers self-training (`y_hat`) label feedback collapse.

    Args:
        rng: NumPy RNG for survey observation noise (`sigma=0.18`).
        crack: Observed structural crack severity `[0.0, 10.0]`.
        supplier: Quarry risk index `[0.0, 1.0]`.
        era: Normalized era risk multiplier `[0.0, 1.0]`.
        proximity: Exponential quarry proximity decay `[0.0, 1.0]`.
        rain: Rainfall exposure index `[0.0, 1.0]`.
        coastal: Exponential coastal exposure decay `[0.0, 1.0]`.
        latent: Unobservable lab mineralogy factor `[0.0, 1.0]`.

    Returns:
        Ground-truth structural risk scores clipped to `[0.0, 10.0]`.
    """
    return np.clip(
        3.6 * (crack / 10.0)
        + 2.4 * supplier
        + 1.8 * era
        + 1.3 * proximity
        + 0.55 * rain
        + 0.35 * coastal
        + 0.30 * latent
        + rng.normal(0.0, 0.18, size=len(crack)),
        0.0,
        10.0,
    )


# ==============================================================================
# 2. Live Production Inference Log Harvester (Headless DNS -> HTTPS Ingress)
# ==============================================================================
def _sanitize_live_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and coerce one harvested `/logs/recent` feature dict against `FEATURE_BOUNDS`.

    Args:
        raw: Untrusted JSON object returned by a production pod's `/logs/recent` endpoint.

    Returns:
        Sanitized dict containing `timestamp_utc` and bounded features, or `None` if any
        required feature is missing, non-numeric, non-finite, or outside domain bounds.
    """
    cleaned: dict[str, Any] = {"timestamp_utc": str(raw.get("timestamp_utc") or "")}
    for col in FEATURE_ORDER:
        low, high = FEATURE_BOUNDS[col]
        try:
            val = float(raw[col])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(val) or not (low <= val <= high):
            return None
        cleaned[col] = int(round(val)) if col == "year_built" else val
    return cleaned


def fetch_live_inference_features(
    max_rows: int = 300,
) -> tuple[list[dict[str, Any]], str]:
    """Harvest up to `max_rows` recent organic feature vectors across `production` replicas.

    Resolution Tiers:
        1. In-cluster headless DNS (`<app>-headless.<prod_ns>.svc.cluster.local:5000`),
           directly scraping every live replica IP (3.0s timeout per pod).
        2. Local HTTPS Ingress fallback (`https://<APP_HOST>/logs/recent`) using
           `Connection: close` over 6 probes to sample round-robin replicas by pod name
           when running outside the cluster (2.5s timeout per request).

    Args:
        max_rows: Maximum chronological rows to retain across all queried pods.

    Returns:
        Tuple `(rows, source_label)` where `source_label` identifies how pods were reached
        (or `([], "")` if no pods/logs are reachable).
    """
    prod_ns = os.environ.get("PRODUCTION_NAMESPACE", "production")
    app_name = os.environ.get("APP_NAME", "donegal-mica-api")
    app_host = os.environ.get("APP_HOST", "mica-prod.localtest.me")
    https_port = os.environ.get("INGRESS_HTTPS_PORT", "443")
    https_suffix = "" if https_port == "443" else f":{https_port}"

    # Tier 1: Direct per-pod scrape via Kubernetes Headless Service A-records
    pod_ips = resolve_headless_pod_ips(app_name, prod_ns)

    if pod_ips:
        harvested: list[dict[str, Any]] = []
        pods_reached = 0
        for ip in pod_ips:
            req = urllib.request.Request(
                f"http://{ip}:5000/logs/recent?limit={max_rows}",
                headers={"Accept": "application/json"},
                method="GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                pods_reached += 1
                for item in payload.get("rows") or []:
                    if isinstance(item, dict):
                        valid = _sanitize_live_row(item)
                        if valid is not None:
                            harvested.append(valid)
            except Exception:
                continue
        if harvested:
            harvested.sort(key=lambda r: r["timestamp_utc"])
            return harvested[-max_rows:], f"k8s_headless_pods({pods_reached})"

    # Tier 2: Local HTTPS Ingress fallback (`Connection: close` samples each replica once by pod name)
    ssl_ctx = build_local_ssl_context()
    by_pod: dict[str, list[dict[str, Any]]] = {}
    for idx in range(6):
        req = urllib.request.Request(
            f"https://{app_host}{https_suffix}/logs/recent?limit={max_rows}",
            headers={"Accept": "application/json", "Connection": "close"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.5, context=ssl_ctx) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            pod_key = str(payload.get("pod") or f"pod-{idx}")
            if pod_key not in by_pod:
                pod_rows: list[dict[str, Any]] = []
                for item in payload.get("rows") or []:
                    if isinstance(item, dict):
                        valid = _sanitize_live_row(item)
                        if valid is not None:
                            pod_rows.append(valid)
                by_pod[pod_key] = pod_rows
        except Exception:
            break

    merged = [row for rows in by_pod.values() for row in rows]
    if merged:
        merged.sort(key=lambda r: r["timestamp_utc"])
        return merged[-max_rows:], f"https_ingress_pods({len(by_pod)})"

    return [], ""


# ==============================================================================
# 3. Synthetic Feature Generation, Oracle Labeling & Dirty-Data Defect Injection
# ==============================================================================
def generate_mica_dataset(
    n_houses: int = 500,
    seed: int = 42,
    inject_defects: bool = True,
    drift_cohort: int = 0,
    live_feature_rows: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Generate `n_houses` Donegal property records plus optional drift cohort or live traffic.

    Args:
        n_houses: Baseline synthetic household count (typically `DATA_ROWS=500`).
        seed: Reproducible PRNG seed (`RANDOM_SEED=42`).
        inject_defects: When `True`, injects 15 `NaN` rainfall rows, 10 `-1.0` crack values,
            and 5 duplicate `house_id` records to exercise Stage 1B (`clean.py`).
        drift_cohort: Optional number of extra 1999-2006 coastal properties appended when
            simulating drift retraining without reachable live inference logs.
        live_feature_rows: Optional organic feature rows harvested from `/logs/recent`.

    Returns:
        Raw DataFrame containing all 6 observable features, `house_id`, `latent_exposure`,
        and `mica_risk_score`.
    """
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
    latent_exposure = _latent_exposure(rng, era_factor, supplier_risk, proximity_factor)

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
    mica_risk_score = _oracle_risk_score(
        rng, crack_severity, supplier_risk, era_factor, proximity_factor,
        rainfall_index, coastal_factor, latent_exposure,
    )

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

    # Append real harvested `/predict` feature vectors (`X`) while preserving all 6 observed
    # features verbatim and computing ground-truth `mica_risk_score` (`y`) via the I.S. 465
    # structural oracle (preventing `y_hat` self-training feedback collapse).
    valid_live = [
        clean_r
        for raw_r in (live_feature_rows or [])
        if (clean_r := _sanitize_live_row(raw_r)) is not None
    ]
    if valid_live:
        n_live = len(valid_live)
        l_rng = np.random.default_rng(seed + 2000 + n_live)
        start_id = int(df["house_id"].max()) + 1 if len(df) > 0 else 1
        l_ids = np.arange(start_id, start_id + n_live, dtype=int)
        l_years = np.array([int(r["year_built"]) for r in valid_live], dtype=int)
        l_supplier = np.array([float(r["supplier_risk"]) for r in valid_live], dtype=float)
        l_dist_zone = np.array([float(r["distance_to_risk_zone_km"]) for r in valid_live], dtype=float)
        l_rain = np.array([float(r["rainfall_index"]) for r in valid_live], dtype=float)
        l_dist_coast = np.array([float(r["distance_to_coast_km"]) for r in valid_live], dtype=float)
        l_crack = np.array([float(r["crack_severity"]) for r in valid_live], dtype=float)

        l_era = _timeline_era_multiplier(l_years)
        l_prox = np.exp(-l_dist_zone / 28.0)
        l_coast = np.exp(-l_dist_coast / 22.0)
        l_latent = _latent_exposure(l_rng, l_era, l_supplier, l_prox)
        l_score = _oracle_risk_score(
            l_rng, l_crack, l_supplier, l_era, l_prox, l_rain, l_coast, l_latent,
        )
        live_df = pd.DataFrame(
            {
                "house_id": l_ids,
                "year_built": l_years,
                "supplier_risk": np.round(l_supplier, 4),
                "distance_to_risk_zone_km": np.round(l_dist_zone, 2),
                "rainfall_index": np.round(l_rain, 4),
                "distance_to_coast_km": np.round(l_dist_coast, 2),
                "latent_exposure": np.round(l_latent, 4),
                "crack_severity": np.round(l_crack, 2),
                "mica_risk_score": np.round(l_score, 2),
            }
        )
        df = pd.concat([df, live_df], ignore_index=True)

    return df


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================
def main() -> None:
    """CLI entrypoint handling `--ingest-live-logs`, `--drift-cohort`, and metadata emission."""
    parser = argparse.ArgumentParser(
        description="Generate Donegal Mica raw dataset, optionally harvesting live production inference logs."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drift-cohort",
        type=int,
        default=0,
        help="Fallback synthetic 1999-2006 coastal cohort size when live pods have 0 reachable logs",
    )
    parser.add_argument(
        "--ingest-live-logs",
        action="store_true",
        help="Harvest organic feature rows from live production pods (/logs/recent) and label via I.S. 465 oracle",
    )
    parser.add_argument(
        "--max-live-rows",
        type=int,
        default=int(os.environ.get("DRIFT_WINDOW_SIZE", "300")),
        help="Maximum organic live rows merged into the baseline dataset (default: DRIFT_WINDOW_SIZE=300)",
    )
    args = parser.parse_args()

    live_rows: list[dict[str, Any]] = []
    effective_cohort = args.drift_cohort
    ingestion_source = "synthetic_baseline"

    if args.ingest_live_logs:
        live_rows, live_src = fetch_live_inference_features(max_rows=max(1, args.max_live_rows))
        if live_rows:
            ingestion_source = live_src
            effective_cohort = 0
        elif effective_cohort > 0:
            ingestion_source = "synthetic_drift_cohort_fallback"
    elif effective_cohort > 0:
        ingestion_source = "synthetic_drift_cohort"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_mica_dataset(
        n_houses=args.rows,
        seed=args.seed,
        inject_defects=True,
        drift_cohort=effective_cohort,
        live_feature_rows=live_rows,
    )
    df.to_csv(args.output, index=False)

    meta_path = args.output.parent / DEFAULT_METADATA_FILENAME
    meta_payload = {
        "ingestion_source": ingestion_source,
        "baseline_rows": args.rows,
        "live_rows_ingested": len(live_rows),
        "synthetic_drift_rows": effective_cohort,
        "unique_houses": int(df["house_id"].nunique()),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    print(
        f"[data.generate] Wrote {len(df)} total rows "
        f"({df['house_id'].nunique()} unique houses, source={ingestion_source}, "
        f"live_rows={len(live_rows)}, drift_cohort={effective_cohort}, "
        f"{df['rainfall_index'].isna().sum()} missing rainfall_index, "
        f"{(df['crack_severity'] < 0).sum()} negative crack_severity) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
