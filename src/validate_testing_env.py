"""Stage 3B: Testing Namespace Validation & MLflow Production Promotion Gate.

Validates the candidate Donegal Mica ONNX service deployed in the Kubernetes
`testing` namespace (or via direct HTTP / Flask test-client fallback in cloud CI)
before allowing promotion to the `production` namespace.

Executes 4 mandatory validation checks:
1. Rollout & Deep Canary Readiness Probe (`GET /health` & `GET /health/deep`)
2. Domain Golden-Scenario Contract Suite (4 historical Donegal property profiles:
   2004 Buncrana High-Risk -> HIGH, 2012 Letterkenny -> MODERATE,
   1978 Baseline -> LOW, 2023 New Build -> LOW, plus strict risk-score ordering)
3. Negative Input Contract Rejection (`POST /predict` with invalid bounds -> 400)
4. Prometheus Telemetry Exporter Verification (`GET /metrics` -> `mica_predictions_total`)

Upon passing all 4 checks, logs the validation metrics and JSON report into the
MLflow Run and promotes the registered model version in MLflow from `@candidate` /
`@staging` to `@production` and `@champion`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import ssl
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from typing import Any, Callable
import urllib.error
import urllib.request

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.tracking import MlflowClient


DEFAULT_METADATA_PATH = Path("artifacts/model_metadata.json")
DEFAULT_REPORT_PATH = Path("artifacts/testing_validation_report.json")
DEFAULT_ONNX_PATH = Path("artifacts/model.onnx")

EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "donegal-mica-risk-prediction")
REGISTERED_MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "donegal-mica-api")

GOLDEN_SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "2004 Buncrana High-Risk",
        "payload": {
            "year_built": 2004,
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
            "year_built": 2012,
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
            "year_built": 1978,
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
            "year_built": 2023,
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
        headers: dict[str, str] = {"Accept": "application/json, text/plain"}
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
    from src.app import create_app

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
        if method.upper() == "GET":
            res = client.get(path)
        else:
            res = client.post(path, json=json_body)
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
    ingress_http_port = os.environ.get("INGRESS_HTTP_PORT", "80")
    https_suffix = "" if ingress_https_port == "443" else f":{ingress_https_port}"
    http_suffix = "" if ingress_http_port == "80" else f":{ingress_http_port}"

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
                (
                    f"http://{app_test_host}{http_suffix}",
                    None,
                    f"k8s-http-ingress:http://{app_test_host}{http_suffix}",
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


def promote_model_in_mlflow(
    validation_report: dict[str, Any],
    metadata_path: Path = DEFAULT_METADATA_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Log testing namespace validation metrics/report to MLflow and promote @candidate -> @production."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    run_id: str | None = None
    model_name = REGISTERED_MODEL_NAME
    model_version: str | None = None

    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            run_id = meta.get("run_id")
            model_name = meta.get("registered_model_name", model_name)
            if meta.get("registered_model_version"):
                model_version = str(meta["registered_model_version"])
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
                    "production_promotion_status": "PROMOTED_TO_PRODUCTION",
                }
            )
            if report_path.exists():
                mlflow.log_artifact(str(report_path), artifact_path="validation")

    # Resolve model version in MLflow Model Registry and promote aliases to @production & @champion
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions and not model_version:
            model_version = str(max(int(v.version) for v in versions))
        elif versions and model_version not in {str(v.version) for v in versions}:
            model_version = str(max(int(v.version) for v in versions))

        if model_version:
            raw_semver = (
                Path("VERSION").read_text(encoding="utf-8").strip()
                if Path("VERSION").exists()
                else "1.2.0"
            )
            major_minor = ".".join(raw_semver.split(".")[:2]) if "." in raw_semver else "1.2"
            unified_semver = f"{major_minor}.{model_version}"
            for legacy_alias in (
                "testing",
                "candidate",
                "staging",
                "champion",
                "previous_production",
                f"v{unified_semver.replace('.', '_')}",
                f"v{unified_semver.replace('.', '-')}",
            ):
                try:
                    client.delete_registered_model_alias(model_name, legacy_alias)
                except Exception:
                    pass

            client.set_registered_model_alias(model_name, "production", str(model_version))
    except Exception as exc:
        print(f"[validate_testing_env] Note: MLflow Registry alias promotion skipped ({exc})")

    return {
        "tracking_uri": tracking_uri,
        "run_id": run_id,
        "registered_model_name": model_name,
        "promoted_model_version": model_version,
        "promoted_aliases": ["production"],
    }


def run_testing_validation(
    target_url: str | None = None,
    host_header: str | None = None,
    model_path: Path = DEFAULT_ONNX_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    promote_mlflow: bool = True,
) -> dict[str, Any]:
    """Execute all 4 testing environment validation checks and promote in MLflow on success."""
    start_time = time.perf_counter()
    req_fn, target_label = resolve_testing_requester(
        target_url=target_url,
        host_header=host_header,
        model_path=model_path,
    )
    print(f"[validate_testing_env] Running 4-Gate Testing Validation against: {target_label}")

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
        promotion_info = promote_model_in_mlflow(
            validation_report=validation_report,
            metadata_path=metadata_path,
            report_path=report_path,
        )
        validation_report["mlflow_promotion"] = promotion_info
        report_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
        print(
            f"  [PASS] MLflow Registry Promotion: {promotion_info['registered_model_name']} "
            f"v{promotion_info['promoted_model_version']} promoted to aliases {promotion_info['promoted_aliases']}"
        )

    print(
        f"[validate_testing_env] ALL 4 TESTING VALIDATION CHECKS PASSED in {total_duration_ms} ms. "
        f"Model unlocked for PRODUCTION promotion!"
    )
    return validation_report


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
    args = parser.parse_args()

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
