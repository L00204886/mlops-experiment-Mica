# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Lightweight MLflow Registry & ONNX Provenance Tracker (`src/monitoring/provenance.py`).

Queries the in-cluster MLflow Model Registry (`1.0s` TTL cache) using stdlib `urllib`
so serving pods stay minimal (`requirements/serving.txt`) and contain zero simulation
or CI/CD orchestration code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any
import urllib.parse as urlparse
import urllib.request

from flask import Flask

from src.common.domain import REGISTERED_MODEL_NAME, detect_major_minor
from src.monitoring.metrics import (
    MODEL_ALIGNMENT_GAUGE,
    compute_onnx_sha256,
    set_build_info_gauge,
)


DEFAULT_CLUSTER_MLFLOW_URI = "http://mlflow-tracking.mlops-infra.svc.cluster.local:5000"


# ==============================================================================
# 1. Stdlib HTTP Helper (Keeps Serving Image Free of `mlflow` / `requests` Deps)
# ==============================================================================
def _http_get_json(url: str, timeout: float = 1.5) -> tuple[int, dict[str, Any]]:
    """Fetch JSON over HTTP/HTTPS using stdlib `urllib`."""
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    ctx: ssl.SSLContext | None = None
    if url.startswith("https://"):
        ca_file = os.environ.get("SSL_CERT_FILE") or (
            str(Path("certs/rootCA.pem")) if Path("certs/rootCA.pem").exists() else None
        )
        ctx = (
            ssl.create_default_context(cafile=ca_file)
            if (ca_file and Path(ca_file).exists())
            else ssl._create_unverified_context()
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), (json.loads(raw) if raw else {})
    except Exception:
        return 0, {}


# ==============================================================================
# 2. Cached MLflow Registry & Cryptographic ONNX SHA-256 Alignment Tracker
# ==============================================================================
class MLflowProvenanceTracker:
    """Resolves baked ONNX SHA-256 and SemVer alignment against MLflow Model Registry."""

    def __init__(self, app: Flask) -> None:
        self.app = app
        self._cache_ts = 0.0
        self._cache_val: dict[str, Any] | None = None
        default_mm = detect_major_minor()
        app.config.setdefault("APP_ENVIRONMENT", os.environ.get("APP_ENVIRONMENT", "production"))
        app.config.setdefault("APP_VERSION", os.environ.get("APP_VERSION", f"v{default_mm}.1-local"))
        app.config.setdefault("MAJOR_MINOR", default_mm)

    def _get_version_tags(self, base: str, encoded_name: str, version: str) -> dict[str, str]:
        if not version:
            return {}
        code, data = _http_get_json(
            f"{base}/api/2.0/mlflow/model-versions/get?name={encoded_name}&version={urlparse.quote(str(version))}"
        )
        if code != 200 or "model_version" not in data:
            return {}
        mv = data["model_version"]
        out = {t["key"]: t["value"] for t in mv.get("tags", [])}
        if mv.get("run_id"):
            out.setdefault("_run_id", mv["run_id"])
        return out

    def fetch_mlflow_registry_state(self, force: bool = False) -> dict[str, Any]:
        """Return live `@production` and `@testing` registry metadata (cached for 1.0s).

        A 1.0s monotonic cache absorbs overlapping 2s Prometheus scrapes and 5s K8s
        readiness probes without contending on MLflow's SQLite backend.
        """
        now = time.monotonic()
        if not force and self._cache_val is not None and (now - self._cache_ts) < 1.0:
            return self._cache_val

        uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_CLUSTER_MLFLOW_URI)
        base = uri.rstrip("/") if uri.startswith(("http://", "https://")) else ""
        encoded_name = urlparse.quote(REGISTERED_MODEL_NAME)
        code, data = (
            _http_get_json(f"{base}/api/2.0/mlflow/registered-models/get?name={encoded_name}")
            if base
            else (0, {})
        )
        if code != 200 or "registered_model" not in data:
            fallback = {"connected": False, "model_name": REGISTERED_MODEL_NAME}
            self._cache_val = fallback
            self._cache_ts = now
            return fallback

        rm = data["registered_model"]
        aliases = {a["alias"]: a["version"] for a in rm.get("aliases", [])}
        versions = rm.get("latest_versions", [])
        latest_ver = versions[0] if versions else {}

        prod_v = str(aliases.get("production") or latest_ver.get("version", "1"))
        cand_v = str(aliases.get("testing") or prod_v)
        mm = detect_major_minor(str(self.app.config.get("APP_VERSION", "")))

        prod_tags = self._get_version_tags(base, encoded_name, prod_v)
        cand_tags = prod_tags if cand_v == prod_v else self._get_version_tags(base, encoded_name, cand_v)

        prod_semver = prod_tags.get("semver") or f"v{mm}.{prod_v}"
        cand_semver = cand_tags.get("semver") or f"v{mm}.{cand_v}"
        if not prod_semver.startswith("v"):
            prod_semver = f"v{prod_semver}"
        if not cand_semver.startswith("v"):
            cand_semver = f"v{cand_semver}"

        active_run = prod_tags.get("_run_id") or latest_ver.get("run_id", "")
        state = {
            "connected": True,
            "model_name": REGISTERED_MODEL_NAME,
            "production_version": prod_semver,
            "candidate_version": cand_semver,
            "raw_production_version": prod_v,
            "raw_candidate_version": cand_v,
            "latest_run_id": active_run[:12],
            "onnx_sha256": prod_tags.get("onnx_sha256", ""),
            "candidate_onnx_sha256": cand_tags.get("onnx_sha256", ""),
        }
        self._cache_val = state
        self._cache_ts = now
        return state

    def get_model_provenance(self) -> dict[str, Any]:
        """Compute live ONNX SHA-256 and update Prometheus alignment + build_info gauges."""
        onnx_file: Path = self.app.config["MODEL_ONNX_PATH"]
        meta_file: Path = onnx_file.parent / "model_metadata.json"
        live_sha = compute_onnx_sha256(onnx_file)

        baked_meta: dict[str, Any] = {}
        if meta_file.exists():
            try:
                baked_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                baked_meta = {}

        mf = self.fetch_mlflow_registry_state()
        env_name = str(self.app.config.get("APP_ENVIRONMENT", "production"))
        target_alias = "testing" if env_name == "testing" else "production"
        mm = detect_major_minor(
            str(
                baked_meta.get("semver")
                or self.app.config.get("APP_VERSION")
                or mf.get("production_version")
                or ""
            )
        )

        raw_baked_ver = (
            baked_meta.get("semver")
            or baked_meta.get("registered_model_version")
            or baked_meta.get("model_version")
            or mf.get("raw_production_version")
            or "1"
        )
        raw_num = str(raw_baked_ver).split(".")[-1].lstrip("v")
        baked_ver = f"v{mm}.{raw_num}"

        prod_reg_ver = str(mf.get("production_version", baked_ver))
        cand_reg_ver = str(mf.get("candidate_version", prod_reg_ver))
        registry_ver = cand_reg_ver if env_name == "testing" else prod_reg_ver

        expected_sha = str(baked_meta.get("onnx_sha256") or live_sha)
        sha_verified = bool(live_sha and (not expected_sha or live_sha == expected_sha))

        release_tag = str(
            self.app.config.get("APP_VERSION") or baked_meta.get("release_tag") or f"{baked_ver}-local"
        )
        image_repo = os.environ.get("IMAGE_NAME", "l00204886/donegal-mica-api")
        container_image = str(baked_meta.get("container_image") or f"{image_repo}:{release_tag}")

        # Compare pod's baked SemVer + live ONNX SHA-256 against its namespace target alias
        # (`@testing` in `testing`, `@production` in `production`) to drive `MODEL_ALIGNMENT_GAUGE`.
        target_reg_sha = str(
            mf.get("candidate_onnx_sha256") if env_name == "testing" else mf.get("onnx_sha256")
        ).strip()
        if not mf.get("connected", False):
            versions_match = True
        else:
            semver_matches = baked_ver == registry_ver
            reg_sha_matches = (not target_reg_sha) or (bool(live_sha) and live_sha == target_reg_sha)
            versions_match = bool(semver_matches and reg_sha_matches)

        is_aligned = bool(sha_verified and versions_match)
        MODEL_ALIGNMENT_GAUGE.set(1.0 if is_aligned else 0.0)
        set_build_info_gauge(
            semver=baked_ver,
            registry_semver=registry_ver,
            release_tag=release_tag,
            mlflow_alias=target_alias,
            onnx_sha256=live_sha,
        )

        return {
            "alignment_status": "ALIGNED" if is_aligned else "VERSION_DRIFT",
            "aligned": is_aligned,
            "environment": env_name,
            "mlflow_alias": target_alias,
            "baked_model_version": baked_ver,
            "mlflow_registry_version": registry_ver,
            "release_tag": release_tag,
            "container_image": container_image,
            "mlflow_run_id": str(baked_meta.get("run_id") or mf.get("latest_run_id") or "")[:12],
            "onnx_sha256": live_sha,
            "onnx_sha256_short": live_sha[:12] if live_sha else "",
            "onnx_sha256_verified": sha_verified,
        }
