# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Predictor Web UI Blueprint (`src/inference/ui.py`).

Serves the interactive Donegal Mica Structural Risk Assessment frontend (`GET /`)
from `src/inference/templates/index.html`, decoupled from the JSON REST API.
"""

from __future__ import annotations

from flask import Blueprint, render_template


def create_ui_blueprint() -> Blueprint:
    """Create Flask Blueprint serving the Donegal Mica Predictor Web UI (`GET /`)."""
    bp = Blueprint("inference_ui", __name__, template_folder="templates")

    @bp.get("/")
    def index() -> str:
        return render_template("index.html")

    return bp
