# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Unit and Packaging Verification Tests for Standalone `github-dispatch-relay` (`tests/test_relay.py`).

Purpose & Context:
    Validates `src/monitoring/relay.py` stdlib purity, isolated `k8s/relay/` manifest
    structure, HTTP endpoint framing, 300s cooldown lock, and env-var reusability.

Why It Exists:
    Enables fast (~0.06s) sandbox-safe testing of the relay HTTP handler and GitHub dispatch
    state machine without opening real TCP listening sockets or calling external GitHub APIs.

Inputs, Outputs & Dependencies:
    - Inputs: `src/monitoring/relay.py`, `k8s/relay/{deployment,kustomization}.yaml`,
      `k8s/infra/kustomization.yaml`.
    - Outputs: 4 passing pytest test cases.
    - Dependencies: `pytest`, `pyyaml`, stdlib `ast`/`io`/`json`/`urllib.request`,
      `src.monitoring.relay`.
"""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import sys
import urllib.request

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.monitoring.relay import RelayService, encode_run_state, make_handler


class _FakeClock:
    """Deterministic manual monotonic clock replacing `time.monotonic` in unit tests."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        """Return the current simulated monotonic timestamp."""
        return self.now


class _FakeHTTPResponse:
    """Minimal context-managed stub mimicking `urllib.request.urlopen` response objects."""

    def __init__(self, status: int, body: dict) -> None:
        self.status = status
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        """Return JSON response body bytes."""
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass


class _InMemorySocket:
    """Minimal socket adapter so `BaseHTTPRequestHandler` parses real HTTP wire bytes without TCP."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self.wfile = io.BytesIO()

    def makefile(self, mode: str, *_args: object) -> io.BytesIO:
        """Expose in-memory read or write byte stream matching Python's `socket.makefile`."""
        return self._rfile if "r" in mode else self.wfile

    def sendall(self, data: bytes) -> None:
        """Append raw HTTP response bytes to internal buffer."""
        self.wfile.write(data)


def _dispatch_http(handler_cls: type, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    """Execute one full HTTP/1.1 request/response cycle through `RelayHandler` in memory.

    Args:
        handler_cls: `BaseHTTPRequestHandler` subclass returned by `make_handler(...)`.
        method: HTTP verb (`"GET"` or `"POST"`).
        path: Request target path (`/health`, `/metrics`, `/webhook`).
        body: Optional JSON request body dictionary.

    Returns:
        Tuple `(http_status_code, raw_response_body_bytes)`.
    """
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: github-dispatch-relay\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw_body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + raw_body
    sock = _InMemorySocket(headers)
    handler_cls(sock, ("127.0.0.1", 0), None)
    raw_resp = sock.wfile.getvalue()
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    status = int(head.splitlines()[0].split()[1])
    return status, resp_body


def test_relay_is_stdlib_only_and_uses_isolated_k8s_bundle() -> None:
    """Ensure `relay.py` uses Python stdlib only and `k8s/relay/` has zero embedded ConfigMap code."""
    relay_src = (REPO_ROOT / "src" / "monitoring" / "relay.py").read_text(encoding="utf-8")
    tree = ast.parse(relay_src)
    mods = {
        (n.names[0].name if isinstance(n, ast.Import) else (n.module or "")).split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
    }
    non_stdlib = sorted(m for m in mods if m and m not in sys.stdlib_module_names)
    assert non_stdlib == [], f"Unexpected non-stdlib imports in relay.py: {non_stdlib}"

    docs = list(yaml.safe_load_all((REPO_ROOT / "k8s" / "relay" / "deployment.yaml").read_text(encoding="utf-8")))
    assert [d.get("kind") for d in docs] == ["Deployment", "Service"]
    container = docs[0]["spec"]["template"]["spec"]["containers"][0]
    assert "donegal-mica-relay" in container["image"]

    kustom = yaml.safe_load((REPO_ROOT / "k8s" / "relay" / "kustomization.yaml").read_text(encoding="utf-8"))
    assert "deployment.yaml" in kustom["resources"]
    assert "donegal-mica-relay" in kustom["images"][0]["newName"]

    infra_kustom = yaml.safe_load((REPO_ROOT / "k8s" / "infra" / "kustomization.yaml").read_text(encoding="utf-8"))
    assert "relay.yaml" not in infra_kustom["resources"]


def test_encode_run_state_codes() -> None:
    """Verify GitHub workflow statuses map to Grafana Stat codes (0..3)."""
    assert encode_run_state({"status": "completed", "conclusion": "failure"}) == 0
    assert encode_run_state({"status": "completed", "conclusion": "success"}) == 1
    assert encode_run_state({"status": "queued"}) == 2
    assert encode_run_state({"status": "in_progress"}) == 3


def test_webhook_dispatch_cooldown_and_metrics(monkeypatch) -> None:
    """Verify non-firing skip, GitHub dispatch, 300s cooldown lock, and HTTP handler responses."""
    monkeypatch.setenv("GITHUB_PAT", "test-token")
    monkeypatch.setenv("GITHUB_REPO", "example/repo")
    monkeypatch.setenv("GIT_BRANCH", "main")

    clock = _FakeClock(1000.0)
    requests_seen: list[tuple[str, str]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: int = 5) -> _FakeHTTPResponse:
        requests_seen.append((req.get_method(), req.full_url))
        if req.get_method() == "POST":
            return _FakeHTTPResponse(204, {})
        return _FakeHTTPResponse(
            200,
            {
                "workflow_runs": [
                    {"path": ".github/workflows/1-ingest-clean.yml", "status": "completed", "conclusion": "success"},
                    {"path": ".github/workflows/2-train-register.yml", "status": "completed", "conclusion": "success"},
                    {"path": ".github/workflows/3-build-deploy.yml", "status": "in_progress", "conclusion": None},
                ]
            },
        )

    service = RelayService(cooldown_s=300.0, gh_cache_ttl_s=5.0, prod_env="production", clock=clock, urlopen=fake_urlopen)
    handler_cls = make_handler(service)

    # 1. Health endpoint
    code, body = _dispatch_http(handler_cls, "GET", "/health")
    assert code == 200 and json.loads(body) == {"status": "ok", "version": "1.0.0"}

    # 2. Non-firing alert is ignored without touching GitHub
    code, body = _dispatch_http(handler_cls, "POST", "/webhook", {"status": "resolved"})
    assert code == 200 and json.loads(body) == {"action": "ignored_non_firing"}

    # 3. Firing alert dispatches WF2 and activates cooldown + optimistic WF2 QUEUED (2)
    code, body = _dispatch_http(handler_cls, "POST", "/webhook", {"status": "firing"})
    assert code == 200 and json.loads(body) == {"action": "dispatched"}

    # 4. Duplicate firing webhook within 300s window is blocked by single-flight cooldown
    clock.now += 30.0
    code, body = _dispatch_http(handler_cls, "POST", "/webhook", {"status": "firing"})
    assert code == 200 and json.loads(body) == {"action": "cooldown_skipped"}
    assert [m for m, _ in requests_seen if m == "POST"] == ["POST"]

    # 5. /metrics exports counter=1, cooldown=1, optimistic wf2=2, and live wf3=3
    clock.now -= 25.0  # t=1005.0, inside 10s optimistic WF2 window
    code, body = _dispatch_http(handler_cls, "GET", "/metrics")
    assert code == 200
    text = body.decode("utf-8")
    assert 'mica_retrain_triggers_total{environment="production",mode="grafana_alert_webhook"} 1' in text
    assert 'mica_relay_cooldown_active{environment="production"} 1' in text
    assert 'mica_github_workflow_status{stage="wf1"} 1' in text
    assert 'mica_github_workflow_status{stage="wf2"} 2' in text
    assert 'mica_github_workflow_status{stage="wf3"} 3' in text


def test_reusable_env_parameterization_and_health_version(monkeypatch) -> None:
    """Verify env vars customize workflow targets, dispatch payload, metric prefix, and /health version."""
    monkeypatch.setenv("GITHUB_PAT", "test-token")
    monkeypatch.setenv("GITHUB_REPO", "other-org/other-service")
    monkeypatch.setenv("GIT_BRANCH", "release")
    monkeypatch.setenv("RELAY_VERSION", "9.9.9")
    monkeypatch.setenv("RELAY_DISPATCH_WORKFLOW", "retrain.yml")
    monkeypatch.setenv("RELAY_DISPATCH_INPUTS", '{"env":"staging"}')
    monkeypatch.setenv("RELAY_STATUS_WORKFLOWS", '{"build":"ci.yml","retrain":"retrain.yml"}')
    monkeypatch.setenv("RELAY_METRICS_PREFIX", "custom")

    seen: list[tuple[str, str, bytes | None]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: int = 5) -> _FakeHTTPResponse:
        seen.append((req.get_method(), req.full_url, req.data))
        if req.get_method() == "POST":
            return _FakeHTTPResponse(204, {})
        return _FakeHTTPResponse(
            200,
            {
                "workflow_runs": [
                    {"path": ".github/workflows/ci.yml", "status": "completed", "conclusion": "success"},
                    {"path": ".github/workflows/retrain.yml", "status": "completed", "conclusion": "success"},
                ]
            },
        )

    handler_cls = make_handler(RelayService(clock=_FakeClock(500.0), urlopen=fake_urlopen))

    code, body = _dispatch_http(handler_cls, "GET", "/health")
    assert code == 200 and json.loads(body) == {"status": "ok", "version": "9.9.9"}

    code, body = _dispatch_http(handler_cls, "POST", "/webhook", {"status": "firing"})
    assert code == 200 and json.loads(body) == {"action": "dispatched"}
    post = next(item for item in seen if item[0] == "POST")
    assert "/repos/other-org/other-service/actions/workflows/retrain.yml/dispatches" in post[1]
    assert json.loads(post[2].decode("utf-8")) == {"ref": "release", "inputs": {"env": "staging"}}

    code, body = _dispatch_http(handler_cls, "GET", "/metrics")
    text = body.decode("utf-8")
    assert code == 200
    assert 'custom_retrain_triggers_total{environment="production",mode="grafana_alert_webhook"} 1' in text
    assert 'custom_github_workflow_status{stage="build"} 1' in text
    assert 'custom_github_workflow_status{stage="retrain"} 2' in text
