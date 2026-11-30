# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Shared Donegal Mica Domain Constants, Feature Contracts, Scenarios & Risk Tiers.

Pipeline Role:
- Central source of truth for feature names, physical validation bounds, canary
  payloads, golden regression scenarios, and I.S. 465 risk-tier thresholds.
- Deliberately uses ONLY Python standard-library imports so it can be imported
  safely inside both training jobs and the slim ONNX Runtime serving container.
"""

from __future__ import annotations

import os
from typing import Any


# ==============================================================================
# 1. MLflow Experiment & Registered Model Identifiers
# ==============================================================================
EXPERIMENT_NAME = os.environ.get(
    "MLFLOW_EXPERIMENT_NAME", "donegal-mica-risk-prediction"
)
REGISTERED_MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "donegal-mica-api")


# ==============================================================================
# 2. Input Feature Contract & Target Definition
# ==============================================================================
# Bounds reflect realistic Donegal housing survey ranges under I.S. 465:
# - year_built:               Construction year (1970-2024; peak mica risk ~1998-2008)
# - supplier_risk:            Aggregate quarry defective-block risk index [0.0, 1.0]
# - distance_to_risk_zone_km: Distance (km) from high-risk quarry epicentre [0.0, 80.0]
# - rainfall_index:           Atlantic driving-rain & freeze-thaw exposure [0.0, 1.0]
# - distance_to_coast_km:     Distance (km) from the Atlantic coastline [0.0, 50.0]
# - crack_severity:           Visual structural cracking index under I.S. 465 [0.0, 10.0]
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "year_built": (1970.0, 2024.0),
    "supplier_risk": (0.0, 1.0),
    "distance_to_risk_zone_km": (0.0, 80.0),
    "rainfall_index": (0.0, 1.0),
    "distance_to_coast_km": (0.0, 50.0),
    "crack_severity": (0.0, 10.0),
}

# Deterministic feature order required by the compiled ONNX tensor input `[N, 6]`
FEATURE_ORDER: list[str] = list(FEATURE_BOUNDS.keys())
FEATURE_COLUMNS: list[str] = FEATURE_ORDER
TARGET_COLUMN = "mica_risk_score"


# ==============================================================================
# 3. Canary Readiness Payload & Pre-Production Golden Validation Scenarios
# ==============================================================================
# High-risk 2004 Buncrana coastal build used by `GET /health/deep` to verify that
# the loaded ONNX Runtime session produces a valid, finite prediction on every probe.
CANARY_PAYLOAD: dict[str, float] = {
    "year_built": 2004.0,
    "supplier_risk": 0.90,
    "distance_to_risk_zone_km": 5.0,
    "rainfall_index": 0.85,
    "distance_to_coast_km": 3.0,
    "crack_severity": 8.0,
}

# Historical Donegal property archetypes enforced by Stage 3C (`src/training/validate_gate.py`)
# before any candidate container is promoted from `testing` to `production`.
VALIDATION_SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "2004 Buncrana High-Risk",
        "payload": {
            "year_built": 2004.0,
            "supplier_risk": 0.92,
            "distance_to_risk_zone_km": 4.5,
            "rainfall_index": 0.88,
            "distance_to_coast_km": 2.0,
            "crack_severity": 8.5,
        },
        "expected_tiers": ("HIGH",),
        "expected_priority": True,
        "min_score": 7.0,
        "max_score": 10.0,
    },
    {
        "name": "2012 Letterkenny Moderate-Risk",
        "payload": {
            "year_built": 2012.0,
            "supplier_risk": 0.45,
            "distance_to_risk_zone_km": 28.0,
            "rainfall_index": 0.65,
            "distance_to_coast_km": 18.0,
            "crack_severity": 4.2,
        },
        "expected_tiers": ("MODERATE",),
        "expected_priority": False,
        "min_score": 3.5,
        "max_score": 6.99,
    },
    {
        "name": "1978 Donegal Town Safe Baseline",
        "payload": {
            "year_built": 1978.0,
            "supplier_risk": 0.05,
            "distance_to_risk_zone_km": 62.0,
            "rainfall_index": 0.55,
            "distance_to_coast_km": 12.0,
            "crack_severity": 0.8,
        },
        "expected_tiers": ("LOW",),
        "expected_priority": False,
        "min_score": 0.0,
        "max_score": 3.99,
    },
    {
        "name": "2023 Post-Regulation New Build",
        "payload": {
            "year_built": 2023.0,
            "supplier_risk": 0.08,
            "distance_to_risk_zone_km": 15.0,
            "rainfall_index": 0.72,
            "distance_to_coast_km": 8.0,
            "crack_severity": 0.3,
        },
        "expected_tiers": ("LOW",),
        "expected_priority": False,
        "min_score": 0.0,
        "max_score": 3.99,
    },
]

# Subset of named payload dicts used by in-cluster `/monitor` validation checks
GOLDEN_SCENARIOS: dict[str, dict[str, float]] = {
    item["name"]: item["payload"] for item in VALIDATION_SCENARIOS[:3]
}


# ==============================================================================
# 4. Risk Tier & Remediation Priority Mapping
# ==============================================================================
def classify_risk_tier(score: float) -> tuple[str, bool]:
    """Map continuous `mica_risk_score` (0.0-10.0) to `(risk_tier, remediation_priority)`.

    Thresholds:
    - HIGH (`>= 7.0`):     Immediate structural engineer core-testing priority (`True`)
    - MODERATE (`4.0-6.99`): Routine monitoring recommended (`False`)
    - LOW (`< 4.0`):       Baseline low structural risk (`False`)
    """
    if score >= 7.0:
        return "HIGH", True
    if score >= 4.0:
        return "MODERATE", False
    return "LOW", False
