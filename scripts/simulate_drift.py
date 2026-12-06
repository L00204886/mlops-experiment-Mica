#!/usr/bin/env python3
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""External Coastal-Surge Drift Traffic Client (`scripts/simulate_drift.py`).

Purpose & Context:
    Sends 300 realistic high-risk Inishowen coastal property requests (`POST /predict`)
    to production (`make simulate-drift`) to demonstrate closed-loop drift detection and
    automated Grafana-triggered retraining live on KinD.

Why It Exists:
    Simulates real external user traffic without cluster secrets or `kubectl`; uses HTTP
    `Connection: close` so NGINX Ingress distributes requests roughly 50/50 across both
    production replicas instead of pinning keep-alive to one pod.

Inputs, Outputs & Dependencies:
    - Inputs: `APP_HOST`, `GRAFANA_HOST`, `TARGET_URL`, `DRIFT_SAMPLES` env vars and
      optional `certs/rootCA.pem`.
    - Outputs: Logged `/predict` traffic inside `production` pods and stdout throughput report;
      exits with status `1` if the endpoint is unreachable.
    - Dependencies: Python standard library only (`concurrent.futures`, `ssl`, `urllib.request`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import ssl
import sys
import time
import urllib.request


# ==============================================================================
# 1. Trusted Local CA Context & High-Risk Coastal Surge Payload Generator
# ==============================================================================
def _build_ssl_context() -> ssl.SSLContext:
    """Trust `./certs/rootCA.pem` (`mkcert`) when available, else fall back to unverified TLS.

    Returns:
        Configured `ssl.SSLContext` for `https://*.localtest.me` Ingress calls.
    """
    ca_path = Path("certs/rootCA.pem")
    if ca_path.exists():
        return ssl.create_default_context(cafile=str(ca_path))
    return ssl._create_unverified_context()


def _make_coastal_surge_payload(rng: random.Random) -> bytes:
    """Synthesize one JSON-encoded 2001-2007 Inishowen coastal property shifting all 6 features.

    Args:
        rng: Seeded `random.Random` instance for deterministic request sequences.

    Returns:
        UTF-8 encoded JSON bytes ready for `POST /predict`.
    """
    return json.dumps(
        {
            "year_built": rng.randint(2001, 2007),
            "supplier_risk": round(rng.uniform(0.85, 0.98), 3),
            "distance_to_risk_zone_km": round(rng.uniform(1.0, 7.5), 2),
            "rainfall_index": round(rng.uniform(0.80, 0.95), 3),
            "distance_to_coast_km": round(rng.uniform(0.5, 4.5), 2),
            "crack_severity": round(rng.uniform(7.0, 9.8), 2),
        }
    ).encode("utf-8")


# ==============================================================================
# 2. Concurrent Round-Robin Traffic Dispatcher (`make simulate-drift`)
# ==============================================================================
def main() -> None:
    """Dispatch concurrent drifted `POST /predict` traffic and report request throughput.

    Exits with code `1` if any target endpoint connection fails.
    """
    host = os.environ.get("APP_HOST", "mica-prod.localtest.me")
    grafana_host = os.environ.get("GRAFANA_HOST", "grafana.localtest.me")
    url = os.environ.get("TARGET_URL", f"https://{host}/predict")
    # 300 requests split ~50/50 across 2 `production` replicas (~150/pod), exceeding
    # `DRIFT_MIN_SAMPLES=100` on BOTH pods simultaneously so KS drift fires within seconds.
    n_requests = int(os.environ.get("DRIFT_SAMPLES", "300"))

    rng = random.Random(2004)
    payloads = [_make_coastal_surge_payload(rng) for _ in range(n_requests)]
    ssl_ctx = _build_ssl_context()

    def _send(body: bytes) -> bool:
        # `Connection: close` forces a fresh TCP/TLS connection per request so NGINX Ingress
        # round-robins evenly across both anti-affinity `production` pods instead of pinning keep-alive.
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Connection": "close"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8, context=ssl_ctx) as resp:
            resp.read()
            return resp.status == 200

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            ok = sum(1 for passed in pool.map(_send, payloads) if passed)
    except Exception as exc:
        print(f"[simulate-drift] ERROR reaching {url}: {exc}", file=sys.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    print(f"[simulate-drift] Sent {ok}/{n_requests} coastal-surge predictions to {url} in {elapsed:.2f}s ({ok / max(elapsed, 0.01):.0f} req/s).")
    print(f"[simulate-drift] Watch Grafana turn RED -> fire webhook -> auto-heal via ArgoCD: https://{grafana_host}")


if __name__ == "__main__":
    main()
