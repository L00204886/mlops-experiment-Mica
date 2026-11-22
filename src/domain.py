"""Shared Donegal Mica Domain Constants, Feature Contracts, Scenarios & Risk Tiers.

Pure-stdlib module imported by `train.py`, `validate_testing_env.py`, `app.py`,
and `monitor_ops.py` so zero heavy ML dependencies are required inside the slim
ONNX Runtime container image.
"""

from __future__ import annotations

import os
from typing import Any


EXPERIMENT_NAME = os.environ.get(
    "MLFLOW_EXPERIMENT_NAME", "donegal-mica-risk-prediction"
)
REGISTERED_MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "donegal-mica-api")

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "year_built": (1970.0, 2024.0),
    "supplier_risk": (0.0, 1.0),
    "distance_to_risk_zone_km": (0.0, 80.0),
    "rainfall_index": (0.0, 1.0),
    "distance_to_coast_km": (0.0, 50.0),
    "crack_severity": (0.0, 10.0),
}
FEATURE_ORDER: list[str] = list(FEATURE_BOUNDS.keys())
FEATURE_COLUMNS: list[str] = FEATURE_ORDER
TARGET_COLUMN = "mica_risk_score"

CANARY_PAYLOAD: dict[str, float] = {
    "year_built": 2004.0,
    "supplier_risk": 0.90,
    "distance_to_risk_zone_km": 5.0,
    "rainfall_index": 0.85,
    "distance_to_coast_km": 3.0,
    "crack_severity": 8.0,
}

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

GOLDEN_SCENARIOS: dict[str, dict[str, float]] = {
    item["name"]: item["payload"] for item in VALIDATION_SCENARIOS[:3]
}


def classify_risk_tier(score: float) -> tuple[str, bool]:
    """Map continuous mica_risk_score (0-10) to risk_tier and remediation_priority."""
    if score >= 7.0:
        return "HIGH", True
    if score >= 4.0:
        return "MODERATE", False
    return "LOW", False
