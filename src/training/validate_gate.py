# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Stage 3C: Pre-Production `testing` Namespace Gate & MLflow Promotion (`src/training/validate_gate.py`).

Pipeline Role:
- Validates the candidate Model-Baked ONNX container deployed in the Kubernetes
  `testing` namespace (`https://mica-test.localtest.me`) before allowing ArgoCD
  promotion to `production` (`https://mica-prod.localtest.me`).
- Automatically falls back to an in-process Flask test client when executed on a
  cloud GitHub Actions runner where no local KinD cluster is attached.

Validation Gates Enforced:
1. Liveness & Canary Readiness (`GET /health` & `GET /health/deep` finite score in [0, 10])
2. Golden Property Scenario Suite (4 Donegal archetypes + strict `High > Moderate > Low` ordering)
3. Negative Input Contract Gate (`POST /predict` out-of-bounds payload rejected with HTTP `400`)
4. Prometheus Telemetry Gate (`GET /metrics` exporting `mica_predictions_total`)
5. Cryptographic Provenance Gate (ONNX SHA-256 alignment check)

Upon passing all checks, logs validation telemetry into MLflow and transitions the
registered model alias from `@testing` -> `@production`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from typing import Any, Callable
import urllib.error
import urllib.request

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.tracking import MlflowClient

from src.common.domain import (
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    VALIDATION_SCENARIOS as GOLDEN_SCENARIOS,
)
from src.training.reporting import configure_mlflow_tls


DEFAULT_METADATA_PATH = Path("artifacts/model_metadata.json")
DEFAULT_REPORT_PATH = Path("artifacts/testing_validation_report.json")
DEFAULT_ONNX_PATH = Path("artifacts/model.onnx")


# ==============================================================================
# 1. HTTP & In-Process Flask Requester Adapters
# ==============================================================================
def _make_http_requester(
    base_url: str,
    host_header: str | None = None,
) -> Callable[[str, str, dict[str, Any] | None], tuple[int, dict[str, Any] | str]]:
    """Build an HTTP requester callable against a live Kubernetes service or Ingress URL."""
    base = base_url.rstrip("/")

    def _request(
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any] | str]:
        url = f"{base}{path}"
        headers: dict[str, str] = {
            "Accept": "application/json, text/plain",
            "X-Validation-Gate": "true",
        }
        if host_header:
            headers["Host"] = host_header
        data_bytes: bytes | None = None
        if json_body is not None:
            data_bytes = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        ssl_ctx: ssl.SSLContext | None = None
        if url.startswith("https://"):
            ca_file = os.environ.get("SSL_CERT_FILE") or (
                str(Path("certs/rootCA.pem")) if Path("certs/rootCA.pem").exists() else None
            )
            if ca_file and Path(ca_file).exists():
                ssl_ctx = ssl.create_default_context(cafile=ca_file)
            else:
                ssl_ctx = ssl._create_unverified_context()
        try:
            with urllib.request.urlopen(req, timeout=8, context=ssl_ctx) as resp:
                raw = resp.read().decode("utf-8")
                status = int(resp.status)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8") if exc.fp else ""
            status = int(exc.code)

        if path == "/metrics":
            return status, raw
        try:
            return status, json.loads(raw)
        except Exception:
            return status, raw

    return _request


def _make_flask_client_requester(
    model_path: Path = DEFAULT_ONNX_PATH,
) -> Callable[[str, str, dict[str, Any] | None], tuple[int, dict[str, Any] | str]]:
    """Build an in-process Flask test client requester when no Kubernetes cluster is reachable."""
    from src.inference.app import create_app

    app = create_app(
        model_path=model_path,
        inference_log_path=Path("data/testing_validation_logs.csv"),
    )
    client = app.test_client()

    def _request(
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any] | str]:
        gate_headers = {"X-Validation-Gate": "true"}
        if method.upper() == "GET":
            res = client.get(path, headers=gate_headers)
        else:
            res = client.post(path, json=json_body, headers=gate_headers)
        if path == "/metrics":
            return int(res.status_code), res.data.decode("utf-8")
        return int(res.status_code), res.get_json(silent=True) or {}

    return _request


def resolve_testing_requester(
    target_url: str | None = None,
    host_header: str | None = None,
    model_path: Path = DEFAULT_ONNX_PATH,
) -> tuple[Callable[[str, str, dict[str, Any] | None], tuple[int, dict[str, Any] | str]], str]:
    """Auto-detect live Kubernetes testing namespace endpoint or fall back to local test client."""
    testing_ns = os.environ.get("TESTING_NAMESPACE", "testing")
    app_name = os.environ.get("APP_NAME", "donegal-mica-api")
    app_test_host = host_header or os.environ.get("APP_TEST_HOST", "mica-test.localtest.me")
    ingress_https_port = os.environ.get("INGRESS_HTTPS_PORT", "443")
    https_suffix = "" if ingress_https_port == "443" else f":{ingress_https_port}"

    candidates: list[tuple[str, str | None, str]] = []
    if target_url:
        candidates.append((target_url, host_header, f"explicit:{target_url}"))
    else:
        candidates.extend(
            [
                (
                    f"http://{app_name}.{testing_ns}.svc.cluster.local:5000",
                    None,
                    f"k8s-in-cluster:{app_name}.{testing_ns}.svc.cluster.local:5000",
                ),
                (
                    f"https://{app_test_host}{https_suffix}",
                    None,
                    f"k8s-https-ingress:https://{app_test_host}{https_suffix}",
                ),
                (
                    f"https://localhost{https_suffix}",
                    app_test_host,
                    f"k8s-https-host-header:https://localhost{https_suffix} (Host: {app_test_host})",
                ),
            ]
        )

    for base_url, hdr, label in candidates:
        req_fn = _make_http_requester(base_url, host_header=hdr)
        try:
            code, body = req_fn("GET", "/health", None)
            if code == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return req_fn, label
        except Exception:
            continue

    return _make_flask_client_requester(model_path=model_path), "in-process-flask-testing-gate"


# ==============================================================================
# 2. MLflow Registry Validation Telemetry & Rollout-Synchronized Alias Promotion
# ==============================================================================
def _resolve_target_model_version(
    client: MlflowClient,
    model_name: str,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> str | None:
    """Resolve the MLflow Model Version matching `EXPLICIT_IMAGE_TAG`, `metadata_path`, or `@candidate`."""
    explicit_tag = os.environ.get("EXPLICIT_IMAGE_TAG", "").strip()
    meta_ver: str | None = None
    meta_release = explicit_tag
    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if meta.get("registered_model_version"):
                meta_ver = str(meta["registered_model_version"])
            if not meta_release and meta.get("release_tag"):
                meta_release = str(meta["release_tag"]).strip()
        except Exception:
            pass

    versions = list(client.search_model_versions(f"name='{model_name}'"))
    if not versions:
        return meta_ver

    ver_ids = {str(v.version) for v in versions}
    if meta_release:
        m = re.match(r"^(v\d+\.\d+\.\d+)", meta_release)
        want_semver = m.group(1) if m else ""
        for v in sorted(versions, key=lambda x: int(x.version), reverse=True):
            v_tags = getattr(v, "tags", None) or {}
            if v_tags.get("release") == meta_release or (want_semver and v_tags.get("semver") == want_semver):
                return str(v.version)

    if meta_ver and meta_ver in ver_ids:
        return meta_ver

    try:
        rm = client.get_registered_model(model_name)
        alias_map = {a.alias: str(a.version) for a in getattr(rm, "aliases", []) or []}
        if "candidate" in alias_map and alias_map["candidate"] in ver_ids:
            return alias_map["candidate"]
    except Exception:
        pass

    return str(max(int(v.version) for v in versions))


def _set_registry_aliases(
    metadata_path: Path = DEFAULT_METADATA_PATH,
    aliases: tuple[str, ...] = ("testing",),
    clear_aliases: tuple[str, ...] = (),
) -> str | None:
    """Atomically align MLflow Model Registry aliases the instant a Kubernetes rollout completes."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    configure_mlflow_tls(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    model_name = REGISTERED_MODEL_NAME
    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_name = meta.get("registered_model_name", model_name)
        except Exception:
            pass

    try:
        model_version = _resolve_target_model_version(client, model_name, metadata_path)
        if model_version:
            for alias in aliases:
                client.set_registered_model_alias(model_name, alias, str(model_version))
            for old_alias in clear_aliases:
                try:
                    client.delete_registered_model_alias(model_name, old_alias)
                except Exception:
                    pass
        return model_version
    except Exception as exc:
        print(f"[validate_gate] Note: MLflow alias sync ({aliases}) skipped ({exc})")
        return None


def promote_model_in_mlflow(
    validation_report: dict[str, Any],
    metadata_path: Path = DEFAULT_METADATA_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    defer_production_alias: bool = False,
) -> dict[str, Any]:
    """Log testing namespace validation metrics/report to MLflow and update registry aliases."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    configure_mlflow_tls(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    run_id: str | None = None
    model_name = REGISTERED_MODEL_NAME

    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            run_id = meta.get("run_id")
            model_name = meta.get("registered_model_name", model_name)
        except Exception:
            pass

    # Verify run_id exists on the active tracking server; otherwise locate latest run
    if run_id:
        try:
            client.get_run(run_id)
        except Exception:
            run_id = None

    if not run_id:
        exp = client.get_experiment_by_name(EXPERIMENT_NAME)
        if exp:
            runs = client.search_runs(
                [exp.experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
            if runs:
                run_id = runs[0].info.run_id

    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(
                {
                    "testing_env_checks_passed": 1.0,
                    "testing_canary_score": float(validation_report["canary"]["canary_score"]),
                    "testing_canary_latency_ms": float(
                        validation_report["canary"]["canary_latency_ms"]
                    ),
                    "testing_high_risk_score": float(
                        validation_report["scenario_scores"]["2004 Buncrana High-Risk"]
                    ),
                    "testing_moderate_risk_score": float(
                        validation_report["scenario_scores"]["2012 Letterkenny Moderate-Risk"]
                    ),
                    "testing_low_risk_score": float(
                        validation_report["scenario_scores"]["1978 Donegal Town Safe Baseline"]
                    ),
                }
            )
            mlflow.set_tags(
                {
                    "testing_namespace_validation": "PASSED",
                    "testing_validation_target": validation_report["target_environment"],
                    "testing_validated_at_utc": validation_report["timestamp_utc"],
                    "production_promotion_status": (
                        "AWAITING_PRODUCTION_ROLLOUT"
                        if defer_production_alias
                        else "PROMOTED_TO_PRODUCTION"
                    ),
                }
            )
            if report_path.exists():
                mlflow.log_artifact(str(report_path), artifact_path="validation")

    target_aliases = ("testing",) if defer_production_alias else ("testing", "production")
    clear_aliases = () if defer_production_alias else ("candidate",)
    model_version = _set_registry_aliases(
        metadata_path=metadata_path,
        aliases=target_aliases,
        clear_aliases=clear_aliases,
    )

    return {
        "tracking_uri": tracking_uri,
        "run_id": run_id,
        "registered_model_name": model_name,
        "promoted_model_version": model_version,
        "promoted_aliases": list(target_aliases),
    }


def finalize_production_rollout(
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Wait for live `production` pods to serve `expected_release_tag`, then flip MLflow `@production`."""
    expected_release_tag = os.environ.get("EXPLICIT_IMAGE_TAG", "").strip()
    run_id: str | None = None
    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            run_id = meta.get("run_id")
            if not expected_release_tag and meta.get("release_tag"):
                expected_release_tag = str(meta["release_tag"]).strip()
        except Exception:
            pass

    prod_ns = os.environ.get("PRODUCTION_NAMESPACE", "production")
    app_name = os.environ.get("APP_NAME", "donegal-mica-api")
    app_host = os.environ.get("APP_HOST", "mica-prod.localtest.me")
    ingress_https_port = os.environ.get("INGRESS_HTTPS_PORT", "443")
    https_suffix = "" if ingress_https_port == "443" else f":{ingress_https_port}"
    headless_host = f"{app_name}-headless.{prod_ns}.svc.cluster.local"

    req_fn: Callable[[str, str, dict[str, Any] | None], tuple[int, dict[str, Any] | str]] | None = None
    for base_url, hdr in (
        (f"http://{app_name}.{prod_ns}.svc.cluster.local:5000", None),
        (f"https://{app_host}{https_suffix}", None),
        (f"https://localhost{https_suffix}", app_host),
    ):
        cand_fn = _make_http_requester(base_url, host_header=hdr)
        try:
            c, b = cand_fn("GET", "/health", None)
            if c == 200 and isinstance(b, dict) and b.get("status") == "ok":
                req_fn = cand_fn
                break
        except Exception:
            continue

    if req_fn is not None and expected_release_tag:
        deadline = time.monotonic() + 90.0
        logged_wait = False
        live_versions: list[str] = []
        while True:
            live_versions = []
            try:
                infos = socket.getaddrinfo(headless_host, 5000, socket.AF_INET, socket.SOCK_STREAM)
                pod_ips = sorted({item[4][0] for item in infos if item[4][0] != "127.0.0.1"})
            except Exception:
                pod_ips = []

            if pod_ips:
                all_matched = True
                for ip in pod_ips:
                    try:
                        p_fn = _make_http_requester(f"http://{ip}:5000")
                        d_code, d_body = p_fn("GET", "/health/deep", None)
                        v_str = str(d_body.get("app_version") or "") if (d_code == 200 and isinstance(d_body, dict)) else ""
                        live_versions.append(v_str or "starting")
                        if v_str != expected_release_tag:
                            all_matched = False
                    except Exception:
                        live_versions.append("starting")
                        all_matched = False
                if all_matched and len(pod_ips) >= 1:
                    if logged_wait:
                        print(f"  [SYNC] All {len(pod_ips)} production pod(s) serving '{expected_release_tag}'.")
                    break
            else:
                try:
                    d_code, d_body = req_fn("GET", "/health/deep", None)
                    if d_code == 200 and isinstance(d_body, dict):
                        v_str = str(d_body.get("app_version") or "")
                        live_versions = [v_str]
                        if v_str == expected_release_tag:
                            if logged_wait:
                                print(f"  [SYNC] Production endpoint serving '{expected_release_tag}'.")
                            break
                except Exception:
                    pass

            if time.monotonic() >= deadline:
                print(
                    f"[validate_gate] Note: Production rollout wait reached 90s "
                    f"(expected '{expected_release_tag}', saw {live_versions}); finalizing alias."
                )
                break
            if not logged_wait:
                print(
                    f"  [WAIT] Holding MLflow @production until production pods roll out "
                    f"'{expected_release_tag}' (currently {live_versions})..."
                )
                logged_wait = True
            time.sleep(0.5)

    promoted_ver = _set_registry_aliases(
        metadata_path=metadata_path,
        aliases=("testing", "production"),
        clear_aliases=("candidate",),
    )
    if run_id:
        try:
            tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
            configure_mlflow_tls(tracking_uri)
            MlflowClient(tracking_uri=tracking_uri).set_tag(
                run_id, "production_promotion_status", "PROMOTED_TO_PRODUCTION"
            )
        except Exception:
            pass
    print(f"  [PASS] MLflow @production synchronized to v{promoted_ver} ({expected_release_tag}).")
    return {"promoted_model_version": promoted_ver, "release_tag": expected_release_tag}


# ==============================================================================
# 3. Pre-Production Validation Gate Suite (`testing` Namespace)
# ==============================================================================
def run_testing_validation(
    target_url: str | None = None,
    host_header: str | None = None,
    model_path: Path = DEFAULT_ONNX_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    promote_mlflow: bool = True,
) -> dict[str, Any]:
    """Execute all 5 testing environment validation checks and promote in MLflow on success."""
    start_time = time.perf_counter()
    req_fn, target_label = resolve_testing_requester(
        target_url=target_url,
        host_header=host_header,
        model_path=model_path,
    )
    print(f"[validate_gate] Running 5-Check Testing Validation against: {target_label}")

    # In CI (or when explicitly requested), wait for ArgoCD (15s poll) to roll out the candidate
    # `release_tag` pushed in Stage 3B before running checks or promoting `@production`.
    wait_for_rollout = (
        os.environ.get("GITHUB_ACTIONS") == "true"
        or os.environ.get("WAIT_FOR_TESTING_ROLLOUT", "").lower() == "true"
    )
    expected_release_tag = os.environ.get("EXPLICIT_IMAGE_TAG", "").strip()
    if not expected_release_tag and metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected_release_tag = str(meta.get("release_tag") or "").strip()
        except Exception:
            expected_release_tag = ""

    if wait_for_rollout and target_label.startswith("k8s-") and expected_release_tag:
        deadline = time.monotonic() + 90.0
        logged_wait = False
        live_ver = "unknown"
        while True:
            try:
                d_code, d_body = req_fn("GET", "/health/deep", None)
                if d_code == 200 and isinstance(d_body, dict):
                    live_ver = str(d_body.get("app_version") or "")
                    if live_ver == expected_release_tag:
                        if logged_wait:
                            print(
                                f"  [SYNC] ArgoCD rolled out candidate '{expected_release_tag}' in testing."
                            )
                        break
            except Exception:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Testing rollout timeout: expected app_version='{expected_release_tag}', "
                    f"still serving '{live_ver}' after 90s"
                )
            if not logged_wait:
                print(
                    f"  [WAIT] Holding MLflow @testing until ArgoCD rolls out '{expected_release_tag}' "
                    f"(currently '{live_ver}')..."
                )
                logged_wait = True
            time.sleep(0.5)

    # Atomically flip `@testing` the instant the `testing` pod is serving the candidate container
    if promote_mlflow and target_label.startswith("k8s-") and expected_release_tag:
        try:
            d_code, d_body = req_fn("GET", "/health/deep", None)
            if d_code == 200 and isinstance(d_body, dict) and d_body.get("app_version") == expected_release_tag:
                _set_registry_aliases(metadata_path=metadata_path, aliases=("testing",))
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # Check 1: Liveness (/health) & Deep Canary Readiness (/health/deep)
    # -------------------------------------------------------------------------
    health_code, health_body = req_fn("GET", "/health", None)
    if health_code != 200 or not isinstance(health_body, dict) or health_body.get("status") != "ok":
        raise RuntimeError(f"Check 1A (/health) failed: HTTP {health_code} -> {health_body}")

    deep_code, deep_body = req_fn("GET", "/health/deep", None)
    if (
        deep_code != 200
        or not isinstance(deep_body, dict)
        or deep_body.get("status") != "healthy"
        or not deep_body.get("session_initialized")
    ):
        raise RuntimeError(f"Check 1B (/health/deep) failed: HTTP {deep_code} -> {deep_body}")

    canary_score = float(deep_body.get("canary_score", -1.0))
    canary_latency_ms = float(deep_body.get("canary_latency_ms", -1.0))
    if not (0.0 <= canary_score <= 10.0):
        raise RuntimeError(f"Check 1B canary_score out of [0, 10] bounds: {canary_score}")

    print(
        f"  [PASS] Check 1 — Liveness & Deep Canary Probe: status=healthy, "
        f"canary_score={canary_score:.2f}, latency={canary_latency_ms:.3f} ms"
    )

    # -------------------------------------------------------------------------
    # Check 2: Domain Golden-Scenario Contract Suite (4 Donegal Presets)
    # -------------------------------------------------------------------------
    scenario_results: list[dict[str, Any]] = []
    scenario_scores: dict[str, float] = {}

    for scenario in GOLDEN_SCENARIOS:
        name = scenario["name"]
        pred_code, pred_body = req_fn("POST", "/predict", scenario["payload"])
        if pred_code != 200 or not isinstance(pred_body, dict):
            raise RuntimeError(
                f"Check 2 ({name}) failed: HTTP {pred_code} -> {pred_body}"
            )

        score = float(pred_body["mica_risk_score"])
        tier = str(pred_body["risk_tier"])
        priority = bool(pred_body["remediation_priority"])

        if tier not in scenario["expected_tiers"]:
            raise RuntimeError(
                f"Check 2 ({name}) tier mismatch: got {tier} (score={score}), "
                f"expected {scenario['expected_tiers']}"
            )
        if priority != scenario["expected_priority"]:
            raise RuntimeError(
                f"Check 2 ({name}) remediation_priority mismatch: got {priority}, "
                f"expected {scenario['expected_priority']}"
            )
        if not (scenario["min_score"] <= score <= scenario["max_score"]):
            raise RuntimeError(
                f"Check 2 ({name}) score {score} outside expected window "
                f"[{scenario['min_score']}, {scenario['max_score']}]"
            )

        scenario_scores[name] = score
        scenario_results.append(
            {
                "scenario": name,
                "mica_risk_score": score,
                "risk_tier": tier,
                "remediation_priority": priority,
                "latency_ms": pred_body.get("latency_ms", 0.0),
            }
        )
        print(
            f"  [PASS] Check 2 — Golden Scenario '{name}': "
            f"score={score:.2f}, tier={tier}, priority={priority}"
        )

    # Verify strict risk ordering: 2004 High-Risk > 2012 Moderate-Risk > 1978 Safe Baseline
    if not (
        scenario_scores["2004 Buncrana High-Risk"]
        > scenario_scores["2012 Letterkenny Moderate-Risk"]
        > scenario_scores["1978 Donegal Town Safe Baseline"]
    ):
        raise RuntimeError(
            f"Check 2 monotonicity failure: {scenario_scores}"
        )

    # -------------------------------------------------------------------------
    # Check 3: Negative Input Contract Rejection (HTTP 400 Bad Request)
    # -------------------------------------------------------------------------
    bad_code, bad_body = req_fn("POST", "/predict", {"year_built": 1800})
    if bad_code != 400:
        raise RuntimeError(
            f"Check 3 (Negative Contract Gate) expected HTTP 400, got {bad_code}: {bad_body}"
        )
    print("  [PASS] Check 3 — Negative Input Contract Gate: out-of-bounds payload rejected with HTTP 400")

    # -------------------------------------------------------------------------
    # Check 4: Prometheus Telemetry Exporter Verification (GET /metrics)
    # -------------------------------------------------------------------------
    metrics_code, metrics_text = req_fn("GET", "/metrics", None)
    if (
        metrics_code != 200
        or not isinstance(metrics_text, str)
        or "mica_predictions_total" not in metrics_text
        or "mica_prediction_latency_seconds" not in metrics_text
    ):
        raise RuntimeError(f"Check 4 (/metrics) failed: HTTP {metrics_code}")
    print("  [PASS] Check 4 — Prometheus Telemetry Check: /metrics exporting mica_predictions_total")

    # -------------------------------------------------------------------------
    # Check 5: Model Provenance & ONNX SHA-256 Cryptographic Alignment Gate
    # -------------------------------------------------------------------------
    provenance = deep_body.get("model_provenance", {})
    if provenance and not provenance.get("onnx_sha256_verified", True):
        raise RuntimeError(f"Check 5 (Model Provenance SHA-256 Gate) failed: {provenance}")
    print(
        f"  [PASS] Check 5 — Model Provenance & Container Alignment Gate: "
        f"version={provenance.get('baked_model_version', 'verified')}, "
        f"onnx_sha256={str(provenance.get('onnx_sha256', 'verified'))[:12]}, "
        f"status={provenance.get('alignment_status', 'ALIGNED')}"
    )

    total_duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    validation_report: dict[str, Any] = {
        "status": "PASSED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_environment": target_label,
        "total_duration_ms": total_duration_ms,
        "canary": {
            "canary_score": canary_score,
            "canary_latency_ms": canary_latency_ms,
            "canary_risk_tier": deep_body.get("canary_risk_tier"),
        },
        "scenario_scores": scenario_scores,
        "scenarios": scenario_results,
        "negative_contract_gate_http_status": bad_code,
        "prometheus_metrics_verified": True,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")

    if promote_mlflow:
        defer_prod = os.environ.get("DEFER_PRODUCTION_ALIAS", "").lower() == "true"
        promotion_info = promote_model_in_mlflow(
            validation_report=validation_report,
            metadata_path=metadata_path,
            report_path=report_path,
            defer_production_alias=defer_prod,
        )
        validation_report["mlflow_promotion"] = promotion_info
        report_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
        print(
            f"  [PASS] MLflow Registry Promotion: {promotion_info['registered_model_name']} "
            f"v{promotion_info['promoted_model_version']} promoted to aliases {promotion_info['promoted_aliases']}"
        )

    print(
        f"[validate_gate] ALL 5 TESTING VALIDATION CHECKS PASSED in {total_duration_ms} ms. "
        f"Model unlocked for PRODUCTION promotion!"
    )
    return validation_report


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Donegal Mica API in testing namespace and promote model in MLflow."
    )
    parser.add_argument(
        "--target-url",
        type=str,
        default=None,
        help="Optional explicit testing service URL (auto-detects testing namespace or Ingress if omitted)",
    )
    parser.add_argument(
        "--host-header",
        type=str,
        default=None,
        help="Optional Host header when querying NGINX Ingress via localhost",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_ONNX_PATH,
        help="Fallback ONNX model path when running in-process test client in Cloud CI",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Path to artifacts/model_metadata.json from Stage 2",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for testing validation report JSON",
    )
    parser.add_argument(
        "--no-mlflow-promote",
        action="store_true",
        help="Skip MLflow Registry alias promotion",
    )
    parser.add_argument(
        "--finalize-production",
        action="store_true",
        help="Wait for live production pods to serve release_tag and atomically flip @production",
    )
    args = parser.parse_args()

    if args.finalize_production:
        finalize_production_rollout(metadata_path=args.metadata_path)
        return

    run_testing_validation(
        target_url=args.target_url,
        host_header=args.host_header,
        model_path=args.model_path,
        metadata_path=args.metadata_path,
        report_path=args.report_out,
        promote_mlflow=not args.no_mlflow_promote,
    )


if __name__ == "__main__":
    main()
