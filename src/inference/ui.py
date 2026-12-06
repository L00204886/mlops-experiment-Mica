# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Predictor Web UI Blueprint (`src/inference/ui.py`).

Purpose & Context:
    Serves the interactive Donegal Mica Structural Risk Assessment web UI (`GET /`) from
    `src/inference/templates/index.html` inside the model-baked serving pod.

Why It Exists:
    Keeps presentation templates cleanly decoupled from the stateless JSON prediction and
    Kubernetes health API (`src/inference/api.py`).

Inputs, Outputs & Dependencies:
    - Inputs: HTTP `GET /` requests and Jinja/HTML asset `templates/index.html`.
    - Outputs: Rendered HTML response.
    - Dependencies: `flask`.
"""

from __future__ import annotations

from flask import Blueprint, render_template


def create_ui_blueprint() -> Blueprint:
    """Create the Flask Blueprint serving the Donegal Mica Predictor Web UI (`GET /`).

    Returns:
        Configured `flask.Blueprint` mounted at `/` by `create_app()`.
    """
    bp = Blueprint("inference_ui", __name__, template_folder="templates")

    @bp.get("/")
    def index() -> str:
        """Render the interactive predictor HTML page."""
        return render_template("index.html")

    return bp
