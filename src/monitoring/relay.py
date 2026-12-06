#!/usr/bin/env python3
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
"""Standalone Grafana Webhook -> GitHub Actions Dispatch Relay & Pipeline Exporter.

Pipeline Role (runs inside `mlops-infra` as `Deployment/github-dispatch-relay`):
1. Receives `POST /webhook` from Grafana Unified Alerting (`MicaDataDriftAutoHeal`),
   guards against duplicate triggers via a configurable cooldown lock (default 300s),
   and dispatches `2-train-register.yml` (`trigger_reason=drift_grafana_webhook_auto_heal`).
2. Polls GitHub Actions REST API (5s TTL cache + 10s optimistic QUEUED state on dispatch)
   so Prometheus and Grafana render live `WF1 / WF2 / WF3` pipeline tiles without storing
   GitHub credentials in Grafana or serving pods.

Runtime Constraint: Uses Python standard library modules ONLY so it runs directly inside
a stock `python:3.11-slim` container mounted via ConfigMap (`k8s/infra/relay.yaml`).
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
from typing import Any, Callable
import urllib.request


WORKFLOW_MAP: tuple[tuple[str, str], ...] = (
    ("wf1", "1-ingest-clean.yml"),
    ("wf2", "2-train-register.yml"),
    ("wf3", "3-build-deploy.yml"),
)


def encode_run_state(run: dict[str, Any]) -> int:
    """Map GitHub workflow run status/conclusion to Grafana Stat threshold codes (0..3)."""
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
        clock: Callable[[], float] = time.monotonic,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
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
        self._clock = clock
        self._urlopen = urlopen
        self._lock = threading.Lock()
        self._dispatches = 0
        self._last_ts = -self.cooldown_s
        self._wf2_optimistic_until = 0.0
        self._gh_cache_ts = -self.gh_cache_ttl_s
        self._gh_states: dict[str, int] = {"wf1": 1, "wf2": 1, "wf3": 1}

    def get_workflow_states(self) -> dict[str, int]:
        """Return latest `WF1`/`WF2`/`WF3` state codes on `GIT_BRANCH` with TTL caching."""
        now = self._clock()
        with self._lock:
            cached_age = now - self._gh_cache_ts
            opt_until = self._wf2_optimistic_until
            snapshot = dict(self._gh_states)

        if cached_age >= self.gh_cache_ttl_s:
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
                    for stage_key, suffix in WORKFLOW_MAP:
                        if stage_key not in seen and path.endswith(suffix):
                            fresh[stage_key] = encode_run_state(run)
                            seen.add(stage_key)
                with self._lock:
                    self._gh_states = fresh
                    self._gh_cache_ts = self._clock()
                    opt_until = self._wf2_optimistic_until
                    snapshot = dict(fresh)
            except Exception:
                with self._lock:
                    self._gh_cache_ts = self._clock()

        if self._clock() < opt_until and snapshot.get("wf2", 1) <= 1:
            snapshot["wf2"] = 2
        return snapshot

    def render_metrics(self) -> str:
        """Render Prometheus exposition text for `/metrics`."""
        with self._lock:
            in_cd = 1 if (self._clock() - self._last_ts) < self.cooldown_s else 0
            dispatches = self._dispatches
        wf = self.get_workflow_states()
        return (
            "# TYPE mica_retrain_triggers_total counter\n"
            f'mica_retrain_triggers_total{{environment="{self.prod_env}",mode="grafana_alert_webhook"}} {dispatches}\n'
            "# TYPE mica_relay_cooldown_active gauge\n"
            f'mica_relay_cooldown_active{{environment="{self.prod_env}"}} {in_cd}\n'
            "# TYPE mica_github_workflow_status gauge\n"
            f'mica_github_workflow_status{{stage="wf1"}} {wf["wf1"]}\n'
            f'mica_github_workflow_status{{stage="wf2"}} {wf["wf2"]}\n'
            f'mica_github_workflow_status{{stage="wf3"}} {wf["wf3"]}\n'
        )

    def handle_alert(self, payload: dict[str, Any]) -> tuple[int, dict[str, str]]:
        """Process a Grafana Unified Alerting webhook payload under single-flight cooldown."""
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
                f"https://api.github.com/repos/{repo}/actions/workflows/2-train-register.yml/dispatches",
                data=json.dumps(
                    {
                        "ref": branch,
                        "inputs": {
                            "trigger_reason": "drift_grafana_webhook_auto_heal",
                            "runner_mode": "auto",
                        },
                    }
                ).encode("utf-8"),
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
                    self._wf2_optimistic_until = now + 10.0
                    self._gh_cache_ts = now - self.gh_cache_ttl_s
                    print(f"[relay] Dispatched 2-train-register.yml (#{self._dispatches})", flush=True)
                    return 200, {"action": "dispatched"}
            except Exception as exc:
                print(f"[relay] GitHub dispatch failed: {exc}", flush=True)

        return 502, {"action": "dispatch_error"}


def make_handler(service: RelayService) -> type[BaseHTTPRequestHandler]:
    """Bind a `BaseHTTPRequestHandler` subclass to a specific `RelayService` instance."""

    class RelayHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _reply(self, code: int, body: str, ctype: str = "application/json") -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/metrics":
                return self._reply(200, service.render_metrics(), "text/plain; version=0.0.4")
            self._reply(200, '{"status":"ok"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else ""
            payload = json.loads(raw or "{}")
            code, result = service.handle_alert(payload)
            self._reply(code, json.dumps(result))

    return RelayHandler


def run_server(
    host: str = "0.0.0.0",
    port: int = 9095,
    service: RelayService | None = None,
) -> ThreadingHTTPServer:
    """Create the `ThreadingHTTPServer` bound to `(host, port)`."""
    return ThreadingHTTPServer((host, port), make_handler(service or RelayService()))


if __name__ == "__main__":
    print("[relay] Listening on 0.0.0.0:9095", flush=True)
    run_server().serve_forever()
