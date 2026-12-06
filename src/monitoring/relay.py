#!/usr/bin/env python3
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Reusable Grafana Webhook -> GitHub Actions Dispatch Relay & Pipeline Exporter (`src/monitoring/relay.py`).

Purpose & Context:
    Runs inside `mlops-infra` (`Deployment/github-dispatch-relay`, port 9095) as the bridge
    between Grafana drift alerts and GitHub Actions retraining (`2-train-register.yml`).

Why It Exists:
    1. Isolates `GITHUB_PAT` and dispatch orchestration from serving pods (`testing`/`production`)
       and from Grafana itself so dashboard restarts never wipe the single-flight cooldown lock.
    2. Exports live `WF1 / WF2 / WF3` GitHub workflow status metrics for Grafana stat panels.

Inputs, Outputs & Dependencies:
    - Inputs: `POST /webhook` JSON alerts (`status`), `GITHUB_PAT`, `GITHUB_REPO`, `GIT_BRANCH`,
      `RELAY_COOLDOWN_SECONDS`, `GITHUB_STATUS_CACHE_SECONDS`, `RELAY_DISPATCH_WORKFLOW`,
      `RELAY_DISPATCH_INPUTS`, `RELAY_STATUS_WORKFLOWS`, `RELAY_METRICS_PREFIX`, `RELAY_PORT`,
      `RELAY_VERSION`.
    - Outputs: GitHub `workflow_dispatch` POSTs, `GET /health` JSON, and Prometheus `/metrics`.
    - Dependencies: Python standard library ONLY (`http.server`, `json`, `threading`, `urllib.request`).
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import urllib.request


WORKFLOW_MAP: tuple[tuple[str, str], ...] = (
    ("wf1", "1-ingest-clean.yml"),
    ("wf2", "2-train-register.yml"),
    ("wf3", "3-build-deploy.yml"),
)
DEFAULT_DISPATCH_WORKFLOW = "2-train-register.yml"
DEFAULT_DISPATCH_INPUTS: dict[str, Any] = {
    "trigger_reason": "drift_grafana_webhook_auto_heal",
    "runner_mode": "auto",
}


def _resolve_relay_version() -> str:
    """Resolve component SemVer from `RELAY_VERSION` env var or bundled `RELAY_VERSION` file.

    Returns:
        Version string (e.g. `"1.0.0"`), falling back to `"dev"` if unconfigured.
    """
    env_ver = os.environ.get("RELAY_VERSION", "").strip()
    if env_ver and env_ver != "dev":
        return env_ver
    for candidate in (
        Path(__file__).resolve().parent / "RELAY_VERSION",
        Path(__file__).resolve().parents[2] / "RELAY_VERSION",
    ):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8").strip()
            if text:
                return text
    return env_ver or "dev"


def _load_status_workflows() -> tuple[tuple[str, str], ...]:
    """Parse `RELAY_STATUS_WORKFLOWS` (JSON object or `k=v` CSV) or fall back to `WORKFLOW_MAP`.

    Returns:
        Immutable tuple of `(stage_label, workflow_filename_suffix)` pairs.

    Raises:
        ValueError: When `RELAY_STATUS_WORKFLOWS` is malformed or resolves to an empty mapping.
    """
    raw = os.environ.get("RELAY_STATUS_WORKFLOWS", "").strip()
    if not raw:
        return WORKFLOW_MAP
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("RELAY_STATUS_WORKFLOWS JSON must be a non-empty object")
        return tuple((str(k).strip(), str(v).strip()) for k, v in parsed.items())
    pairs: list[tuple[str, str]] = []
    for item in raw.split(","):
        stage, sep, workflow = item.partition("=")
        if not sep or not stage.strip() or not workflow.strip():
            raise ValueError(f"Invalid RELAY_STATUS_WORKFLOWS entry: {item!r}")
        pairs.append((stage.strip(), workflow.strip()))
    return tuple(pairs)


def _load_dispatch_inputs() -> dict[str, Any]:
    """Parse JSON `RELAY_DISPATCH_INPUTS` or return Donegal Mica defaults.

    Returns:
        Dictionary passed as `"inputs"` in GitHub's `workflow_dispatch` JSON body.

    Raises:
        ValueError: When `RELAY_DISPATCH_INPUTS` parses to a non-dict JSON type.
    """
    raw = os.environ.get("RELAY_DISPATCH_INPUTS", "").strip()
    if not raw:
        return dict(DEFAULT_DISPATCH_INPUTS)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("RELAY_DISPATCH_INPUTS must be a JSON object")
    return parsed


def encode_run_state(run: dict[str, Any]) -> int:
    """Map a GitHub Actions workflow run dictionary to Grafana numeric Stat codes (`0..3`).

    Args:
        run: Single element from GitHub REST `/actions/runs` (`workflow_runs` array).

    Returns:
        `3` for `in_progress` (RUNNING), `2` for queued/waiting states (QUEUED),
        `1` for completed+success or unknown (SUCCESS), `0` for completed non-success (FAILED).
    """
    st = str(run.get("status") or "")
    if st == "in_progress":
        return 3  # RUNNING (blue)
    if st in ("queued", "waiting", "requested", "pending"):
        return 2  # QUEUED (yellow)
    if st == "completed":
        return 1 if run.get("conclusion") == "success" else 0  # 1=SUCCESS (green), 0=FAILED (red)
    return 1


class RelayService:
    """Thread-safe cooldown state, GitHub workflow poller, and webhook dispatcher."""

    def __init__(
        self,
        cooldown_s: float | None = None,
        gh_cache_ttl_s: float | None = None,
        prod_env: str | None = None,
        dispatch_workflow: str | None = None,
        dispatch_inputs: dict[str, Any] | None = None,
        status_workflows: tuple[tuple[str, str], ...] | None = None,
        metrics_prefix: str | None = None,
        version: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        """Initialize relay configuration, cooldown state, and injectable clock/HTTP transport.

        Args:
            cooldown_s: Single-flight cooldown seconds between dispatches (`RELAY_COOLDOWN_SECONDS`).
            gh_cache_ttl_s: GitHub `/actions/runs` poll cache TTL (`GITHUB_STATUS_CACHE_SECONDS`).
            prod_env: Environment label exported on Prometheus gauges (`PRODUCTION_NAMESPACE`).
            dispatch_workflow: Target workflow filename to dispatch (`RELAY_DISPATCH_WORKFLOW`).
            dispatch_inputs: Payload inputs sent on dispatch (`RELAY_DISPATCH_INPUTS`).
            status_workflows: Ordered `(stage, suffix)` pairs monitored for `/metrics`.
            metrics_prefix: Prometheus metric name prefix (`RELAY_METRICS_PREFIX`).
            version: Reported component version string (`RELAY_VERSION`).
            clock: Monotonic time source (injectable for deterministic unit tests).
            urlopen: HTTP opener callable (injectable for sandboxed/mocked unit tests).
        """
        self.cooldown_s = (
            float(os.environ.get("RELAY_COOLDOWN_SECONDS", "300"))
            if cooldown_s is None
            else float(cooldown_s)
        )
        self.gh_cache_ttl_s = (
            float(os.environ.get("GITHUB_STATUS_CACHE_SECONDS", "5"))
            if gh_cache_ttl_s is None
            else float(gh_cache_ttl_s)
        )
        self.prod_env = (
            os.environ.get("PRODUCTION_NAMESPACE", "production")
            if prod_env is None
            else prod_env
        )
        self.dispatch_workflow = (
            os.environ.get("RELAY_DISPATCH_WORKFLOW", "").strip() or DEFAULT_DISPATCH_WORKFLOW
            if dispatch_workflow is None
            else dispatch_workflow
        )
        self.dispatch_inputs = (
            _load_dispatch_inputs() if dispatch_inputs is None else dict(dispatch_inputs)
        )
        self.status_workflows = (
            _load_status_workflows() if status_workflows is None else tuple(status_workflows)
        )
        self.metrics_prefix = (
            os.environ.get("RELAY_METRICS_PREFIX", "").strip() or "mica"
            if metrics_prefix is None
            else metrics_prefix
        )
        self.version = _resolve_relay_version() if version is None else version
        self._dispatch_stage = next(
            (stage for stage, wf in self.status_workflows if wf == self.dispatch_workflow),
            None,
        )
        self._clock = clock
        self._urlopen = urlopen
        self._lock = threading.Lock()
        self._dispatches = 0
        # Initialize `_last_ts` / `_gh_cache_ts` in the past so the first webhook dispatch
        # and first `/metrics` scrape are never suppressed immediately after startup.
        self._last_ts = -self.cooldown_s
        self._optimistic_until = 0.0
        self._gh_cache_ts = -self.gh_cache_ttl_s
        self._gh_states: dict[str, int] = {stage: 1 for stage, _ in self.status_workflows}

    def get_workflow_states(self) -> dict[str, int]:
        """Fetch latest monitored workflow run states on `GIT_BRANCH` with TTL caching.

        Degrades gracefully by advancing `_gh_cache_ts` on GitHub API failures (4s timeout)
        so failing polls never flood GitHub every 2s. During the 10s optimistic window after
        a successful dispatch, promotes the dispatched stage from `<= 1` to `2` (`QUEUED`)
        so Grafana tiles reflect pending dispatches before GitHub registers the run.

        Returns:
            Mapping from stage label (e.g. `"wf1"`) to numeric status code (`0..3`).
        """
        now = self._clock()
        with self._lock:
            cached_age = now - self._gh_cache_ts
            opt_until = self._optimistic_until
            snapshot = dict(self._gh_states)

        if self.status_workflows and cached_age >= self.gh_cache_ttl_s:
            token = os.environ.get("GITHUB_PAT", "").strip()
            repo = os.environ.get("GITHUB_REPO", "").strip()
            branch = os.environ.get("GIT_BRANCH", "main").strip()
            headers = {
                "Accept": "application/vnd.github+json",
                "User-Agent": "donegal-mica-grafana-relay",
            }
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(
                f"https://api.github.com/repos/{repo}/actions/runs?branch={branch}&per_page=15",
                headers=headers,
                method="GET",
            )
            try:
                with self._urlopen(req, timeout=4) as resp:
                    runs = json.loads(resp.read().decode("utf-8")).get("workflow_runs") or []
                fresh = dict(snapshot)
                seen: set[str] = set()
                for run in runs:
                    path = str(run.get("path") or "")
                    for stage_key, suffix in self.status_workflows:
                        if stage_key not in seen and path.endswith(suffix):
                            fresh[stage_key] = encode_run_state(run)
                            seen.add(stage_key)
                with self._lock:
                    self._gh_states = fresh
                    self._gh_cache_ts = self._clock()
                    opt_until = self._optimistic_until
                    snapshot = dict(fresh)
            except Exception:
                with self._lock:
                    self._gh_cache_ts = self._clock()

        if self._dispatch_stage and self._clock() < opt_until and snapshot.get(self._dispatch_stage, 1) <= 1:
            snapshot[self._dispatch_stage] = 2
        return snapshot

    def render_metrics(self) -> str:
        """Render Prometheus exposition text for `GET /metrics`.

        Returns:
            UTF-8 OpenMetrics text containing dispatch counter, active cooldown indicator,
            and per-stage workflow status gauges.
        """
        with self._lock:
            in_cd = 1 if (self._clock() - self._last_ts) < self.cooldown_s else 0
            dispatches = self._dispatches
        wf = self.get_workflow_states()
        prefix = self.metrics_prefix
        lines = [
            f"# TYPE {prefix}_retrain_triggers_total counter",
            f'{prefix}_retrain_triggers_total{{environment="{self.prod_env}",mode="grafana_alert_webhook"}} {dispatches}',
            f"# TYPE {prefix}_relay_cooldown_active gauge",
            f'{prefix}_relay_cooldown_active{{environment="{self.prod_env}"}} {in_cd}',
            f"# TYPE {prefix}_github_workflow_status gauge",
        ]
        for stage_key, _ in self.status_workflows:
            lines.append(f'{prefix}_github_workflow_status{{stage="{stage_key}"}} {wf[stage_key]}')
        return "\n".join(lines) + "\n"

    def handle_alert(self, payload: dict[str, Any]) -> tuple[int, dict[str, str]]:
        """Process a Grafana Unified Alerting webhook under the single-flight cooldown lock.

        Args:
            payload: Parsed JSON request body from Grafana (checks `payload["status"]`).

        Returns:
            Tuple `(http_status, result_dict)`:
            - `200` with `ignored_non_firing`, `cooldown_skipped`, `missing_pat`, or `dispatched`.
            - `502` with `dispatch_error` if GitHub rejects or times out (6s) the dispatch POST.
        """
        if payload.get("status") != "firing":
            print(f"[relay] Alert state={payload.get('status')} (no dispatch needed)", flush=True)
            return 200, {"action": "ignored_non_firing"}

        token = os.environ.get("GITHUB_PAT", "").strip()
        repo = os.environ.get("GITHUB_REPO", "").strip()
        branch = os.environ.get("GIT_BRANCH", "main").strip()

        with self._lock:
            now = self._clock()
            if (now - self._last_ts) < self.cooldown_s:
                print("[relay] Single-flight cooldown active; skipping duplicate webhook", flush=True)
                return 200, {"action": "cooldown_skipped"}
            if not token:
                print("[relay] WARNING: GITHUB_PAT missing in mlops-infra", flush=True)
                return 200, {"action": "missing_pat"}

            req = urllib.request.Request(
                f"https://api.github.com/repos/{repo}/actions/workflows/{self.dispatch_workflow}/dispatches",
                data=json.dumps({"ref": branch, "inputs": self.dispatch_inputs}).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "Content-Type": "application/json",
                    "User-Agent": "donegal-mica-grafana-relay",
                },
                method="POST",
            )
            try:
                with self._urlopen(req, timeout=6) as resp:
                    code = int(resp.status)
                if code in (200, 201, 204):
                    self._last_ts = now
                    self._dispatches += 1
                    self._optimistic_until = now + 10.0
                    self._gh_cache_ts = now - self.gh_cache_ttl_s
                    print(
                        f"[relay] Dispatched {self.dispatch_workflow} (#{self._dispatches})",
                        flush=True,
                    )
                    return 200, {"action": "dispatched"}
            except Exception as exc:
                print(f"[relay] GitHub dispatch failed: {exc}", flush=True)

        return 502, {"action": "dispatch_error"}


def make_handler(service: RelayService) -> type[BaseHTTPRequestHandler]:
    """Bind a `BaseHTTPRequestHandler` subclass to a specific `RelayService` instance.

    Args:
        service: Shared thread-safe `RelayService` managing cooldown and GitHub polls.

    Returns:
        HTTP request handler class ready for `ThreadingHTTPServer`.
    """

    class RelayHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            """Silence default BaseHTTPRequestHandler stderr logs (relay emits structured `[relay]` lines)."""
            pass

        def _reply(self, code: int, body: str, ctype: str = "application/json") -> None:
            """Write HTTP status, headers, and UTF-8 payload."""
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            """Serve `/metrics` Prometheus exposition text or `/health` readiness JSON."""
            if self.path == "/metrics":
                return self._reply(200, service.render_metrics(), "text/plain; version=0.0.4")
            self._reply(200, json.dumps({"status": "ok", "version": service.version}))

        def do_POST(self) -> None:
            """Decode Grafana webhook JSON payload and delegate to `RelayService.handle_alert`."""
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else ""
            payload = json.loads(raw or "{}")
            code, result = service.handle_alert(payload)
            self._reply(code, json.dumps(result))

    return RelayHandler


def run_server(
    host: str = "0.0.0.0",
    port: int | None = None,
    service: RelayService | None = None,
) -> ThreadingHTTPServer:
    """Create the multi-threaded HTTP server bound to `(host, port)`.

    Args:
        host: Bind address (`0.0.0.0` inside containers).
        port: TCP port (defaults to `RELAY_PORT` env var or `9095`).
        service: Optional pre-built `RelayService` instance.

    Returns:
        Configured `ThreadingHTTPServer` ready for `.serve_forever()`.
    """
    listen_port = int(os.environ.get("RELAY_PORT", "9095")) if port is None else port
    return ThreadingHTTPServer((host, listen_port), make_handler(service or RelayService()))


if __name__ == "__main__":
    listen_port = int(os.environ.get("RELAY_PORT", "9095"))
    svc = RelayService()
    print(f"[relay] Version {svc.version} listening on 0.0.0.0:{listen_port}", flush=True)
    run_server(port=listen_port, service=svc).serve_forever()
