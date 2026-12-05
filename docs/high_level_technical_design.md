# High-Level Technical Design: Donegal Mica Risk MLOps Platform

## 1. Architectural Overview
The platform implements a decoupled, reproducible MLOps pipeline in Python for predicting Donegal housing defective-block remediation risk (`mica_risk_score`, scale `0.0` to `10.0`) using CSV-backed data artifacts, portable **`.env` environment configuration**, **stock MLflow v2** lineage and rollout-synchronized model registry management (`@candidate` → `@testing` → `@production` with auto-detected SemVer tags), a **multi-arch (`linux/amd64,linux/arm64`) model-baked ONNX Runtime Flask container** (`docker/Dockerfile` + `requirements/serving.txt`), 3 serialized GitHub Actions workflows (orchestrated via `Makefile` and `scripts/`), closed-loop **Grafana Unified Alerting** webhook retraining with **headless DNS live inference log harvesting** (`GET /logs/recent`), and declarative **Kustomize** GitOps deployment via **ArgoCD (`15s` poll)** across isolated **`testing`** and **`production`** namespaces over trusted **`mkcert` HTTPS (`:443`)** on a **3-Node KinD** cluster.

![Donegal Mica MLOps Pipeline Architecture](end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data & Live Log Harvest<br/>(generate.py + clean.py)"] --> S2["02. Hybrid Training<br/>(train.py -> MLflow @candidate)"]
    S2 --> S3["03. Multi-Arch Build & Testing Gate<br/>(OCI Gate + 5 Checks -> @testing)"]
    S3 --> S4["04. HA Production Rollout<br/>(Headless Sync -> @production)"]
    S4 --> S5["05. KS Monitoring & Grafana Alert<br/>(2s Prometheus + Relay :9095)"]
    S5 -->|"Drift >= 30% -> Harvest /logs/recent"| S1
```

---

## 2. Modular Package Design, Zero-Credential Serving & Portable Configuration
* **Single-Responsibility Python Subpackages (`src/` & `scripts/`):**
  * `src/common/domain.py`: Stdlib-only I.S. 465 feature bounds, canonical column order, golden Donegal property scenarios, risk-tier rules (`LOW` `< 4.0`, `MODERATE` `4.0–6.99`, `HIGH` `>= 7.0`), and 4-tier automatic `X.Y` SemVer resolution (`detect_major_minor()`).
  * `src/data/{generate,clean}.py`: Stage 1A synthetic Donegal housing generator + headless DNS `/logs/recent` organic feature harvester (`--ingest-live-logs`) with I.S. 465 oracle ground-truth labeling, and Stage 1B Pandera validation, median imputation, and leakage removal.
  * `src/training/{train,reporting,sync_mlflow,validate_gate}.py`: Stage 2 RandomForest training/CV/MLflow `@candidate` staging/ONNX export, concise Markdown model cards, cold-start container provenance hydration (`sync_mlflow.py`), Stage 3C 5-check `testing` gate (`@testing`), and Stage 3D headless per-replica `@production` promotion.
  * `src/inference/{app,api,ui}.py`: Gunicorn WSGI factory (`src.inference.app:app`) composing the pure JSON REST API (`/predict`, `/health`, `/health/deep`, `/logs/recent`) and Predictor Web UI (`GET /`), isolating synthetic CI/UI preset clicks out of `inference_logs.csv`.
  * `src/monitoring/{metrics,provenance,drift_cli}.py` & `scripts/simulate_drift.py`: Prometheus `/metrics` exporter with pure-NumPy two-sample KS drift math (`100`-sample gate, `p < 0.05` & `D >= 0.25`), `1.0s`-cached stdlib `urllib` MLflow provenance tracker (`provenance.py` — zero CI tokens in serving pods), standalone Evidently HTML report CLI (`make drift-check`), and external 300-request coastal-surge client (`make simulate-drift`).
* **Split Dependencies (`requirements/`) & Multi-Arch Container (`docker/Dockerfile`):**
  * `requirements/serving.txt` installs only **5 lightweight runtime packages** (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`) inside `python:3.11-slim` (`--workers 1 --threads 4` so per-pod Prometheus counters and CSV drift windows stay unified), excluding training/CI libraries and all GitHub credentials.
  * `requirements/pipeline.txt` extends `-r serving.txt` with training, Pandera, MLflow, Evidently, and `pytest` packages for local `.venv` and GitHub Actions runners.
* **Centralized `.env` Portability (`.env.example` & `scripts/{common,configure_env}.sh`):** Repository, Docker Hub, KinD topology, MLOps gates, and Section 5 observability settings (`2s` scrape/refresh, `10s` alert eval/for, `300s` relay cooldown, `5ms` latency SLO) live in `.env`. `make configure` updates all Kubernetes, Kustomize, KinD, ArgoCD, Prometheus, and Grafana manifests (via AST-safe YAML/JSON updates in `sync_monitoring_manifest()`).
* **Leakage Prevention & Data Contract (`src/data/clean.py`):** Deduplicates raw records (`data/raw/mica_houses.csv`) by `house_id`, converts out-of-range `crack_severity` (`-1.0`) to `NaN`, applies median imputation, and **drops `house_id` and `latent_exposure`** (unobservable lab core-sample mineralogy) before enforcing `CLEAN_MICA_SCHEMA` (`strict=True`) and computing a deterministic SHA-256 hash.

---

## 3. Rollout-Synchronized MLflow Aliases, Multi-Arch OCI Gate & Multi-Namespace Serving
* **Stage 2 Training & `@candidate` Staging (`src/training/train.py`):** Fits a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`, `min_samples_leaf=2`) on an 80/20 split with 5-fold CV, enforces Gate 1 (`Holdout R² >= MIN_R2` `0.80`) before compiling `artifacts/model.onnx` (`opset=15`), verifies numerical parity against `onnxruntime`, logs `ingestion_source` and `live_rows_ingested` to MLflow (`https://mlflow.localtest.me`), and stages the version under **`@candidate`** so live `@testing` and `@production` aliases never show false drift while the container builds.
* **Stage 3A/3B Multi-Arch Buildx & Pre-GitOps OCI Manifest Gate (`scripts/pipeline.sh`):** Builds and pushes `linux/amd64,linux/arm64` tags (`v1.2.<N>-g<sha7>`, `v1.2.<N>`, `latest`) using explicit `BUILDX_BUILDER` and registry `:buildcache`. Before Stage 3B writes `newTag` to `origin/gitops` (`k8s/overlays/testing`), `verify_remote_image_manifest` queries Docker Hub's OCI Registry v2 API to assert both `linux/amd64` and `linux/arm64` exist in the manifest index, eliminating cross-architecture `ImagePullBackOff`.
* **Stage 3C Pre-Production Validation in `testing` (`src/training/validate_gate.py`):** Waits (`0.5s` poll) until ArgoCD rolls out the candidate pod at `https://mica-test.localtest.me`, atomically flips **`@testing`**, and enforces **5 mandatory checks**:
  1. **Liveness & Deep Canary Probe:** `GET /health` (`200 OK`) and `GET /health/deep` (`200 OK`, finite 2004 Buncrana canary score in `[0.0, 10.0]`).
  2. **4 Donegal Golden Property Scenarios:** Asserts expected tiers and strict monotonic risk ordering (`2004 High > 2012 Moderate > 1978 Safe`).
  3. **Negative Contract Rejection Gate:** Asserts `HTTP 400 Bad Request` on out-of-bounds payload (`year_built: 1800`).
  4. **Prometheus Telemetry Scrape:** Verifies `GET /metrics` exports `mica_predictions_total` and `mica_prediction_latency_seconds`.
  5. **Cryptographic Model Provenance Gate:** Verifies live ONNX SHA-256 parity against baked container metadata.
* **Stage 3D Per-Replica `production` Promotion:** Commits the validated `newTag` to `origin/gitops` (`k8s/overlays/production`), resolves every replica IP via headless DNS (`donegal-mica-api-headless.production.svc.cluster.local`) across `worker` and `worker2`, waits until all `production` pods serve the new tag, flips **`@production`** (clearing `@candidate`), and updates the `:production` Docker Hub alias.

---

## 4. Serialized CI/CD Workflows, 15s ArgoCD GitOps & Grafana Auto-Heal Relay
* **Three GitHub Actions Workflows (Sharing `Makefile` Targets & `mlops-release-pipeline` Concurrency Lock):**
  1. **Ingestion, Cleaning & Pytest (`1-ingest-clean.yml` → `make ingest-clean && make test`):** Gates PRs and `main` code pushes (`paths-ignore` skips docs-only edits) and uploads `cleaned-mica-dataset`.
  2. **Hybrid Training & `@candidate` Staging (`2-train-register.yml` → `make train`):** Dynamically routes via `select-runner` (`fromJson`) onto the in-cluster KinD runner pod (`k8s/infra/github-runner.yaml`, least-privilege `default` ServiceAccount) when online or falls back to `ubuntu-latest`, uploading `model.onnx`, `reference_data.csv`, and `model_metadata.json`.
  3. **Multi-Arch Build, `testing` Gate & `production` Promotion (`3-build-deploy.yml`):** Shares `concurrency.group: mlops-release-pipeline` (`cancel-in-progress: false`) with Workflow 2 so back-to-back triggers queue cleanly until `production` finishes rolling out.
* **Observability & Closed-Loop Auto-Heal (`k8s/infra/monitoring.yaml`):**
  * **Prometheus (`2s` Pod SD):** Scrapes only `Running + Ready + non-terminating` pods across `production` and `testing`, avoiding stale series during rolling updates.
  * **Grafana Unified Alerting + `github-dispatch-relay` Sidecar (`mlops-infra`):** Evaluates `MicaDataDriftAutoHeal` every `10s` (`for: 10s`, `mica_drift_share > 0.299`) and POSTs to `http://127.0.0.1:9095/webhook`. The co-located `relay.py` sidecar holds `GITHUB_PAT` strictly inside `mlops-infra`, enforces a `300s` (5-minute) single-flight cooldown lock, dispatches `2-train-register.yml`, and exports live `WF1 / WF2 / WF3` pipeline status gauges (`5s` cache TTL).

---

## 5. Branching Governance, Version Upgrades & Closed-Loop Drift Lifecycle

* **Two-Branch Ruleset Model (`make github-rules`):**
  * **`main` (Application Code & Contracts):** Protected by `donegal-mica-main-protection` — blocks deletion/force-push, requires Pull Requests, and requires Workflow 1 to pass before merge.
  * **`gitops` (ArgoCD Deployment State):** Protected by `donegal-mica-gitops-protection` — blocks deletion/force-push while allowing automated detached-`worktree` Kustomize commits from Stage 3B/3D without polluting `main` or triggering CI loops.
* **Three Coordinated Release & Rollback Flows (`v<MAJOR>.<MINOR>.<MODEL_VER>-g<SHA7>`):**
  1. **Application Code / SemVer Track Upgrade:** Open PR from `feat/*` or `fix/*` to `main` (gated by Workflow 1) → merge chains Workflow 1 → Workflow 2 (`@candidate` `vN+1`) → Workflow 3 (multi-arch push + OCI gate → `testing` `@testing` 5-check gate → `production` `@production`).
  2. **Closed-Loop Drift Auto-Healing with Live Pod Log Harvest:** Running `make simulate-drift` sends 300 coastal-surge `POST /predict` requests (`Connection: close` splits ~150 onto each `production` replica, clearing the `100`-sample gate). Grafana's `MicaDataDriftAutoHeal` fires into `github-dispatch-relay`, dispatching Workflow 2 (`trigger_reason=drift_grafana_webhook_auto_heal`). Stage 1 calls `GET /logs/recent` across both `production` pods via headless DNS to harvest up to `300` real organic feature vectors (`y_hat` stripped), labels ground truth via the I.S. 465 domain oracle (falling back to `--drift-cohort 120` if KinD is offline), validates with Pandera, and rolls out an updated `model.onnx` + `reference_data.csv` via Workflow 3, resetting drift to `0%`.
  3. **Manual GitOps Pin / Instant Rollback:** Run `IMAGE_TAG=v1.2.34-geb5c7a8 make promote-production`. `scripts/pipeline.sh` verifies the remote multi-arch OCI manifest on Docker Hub, updates `origin/gitops`, and lets ArgoCD roll back `production` pods cleanly without retraining.
