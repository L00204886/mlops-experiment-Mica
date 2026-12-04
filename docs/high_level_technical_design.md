# High-Level Technical Design: Donegal Mica Risk MLOps Platform

## 1. Architectural Overview
The platform implements a decoupled, reproducible MLOps pipeline in Python for predicting Donegal housing defective-block remediation risk (`mica_risk_score`, scale `0.0` to `10.0`) using CSV-backed data artifacts, portable **`.env` environment configuration**, **stock MLflow v2** lineage and gated model registry management (`@testing` → `@production` with unified SemVer tags), a **slim model-baked ONNX Runtime Flask container** (`docker/Dockerfile` + `requirements/serving.txt`), GitHub Actions CI/CD and continuous retraining (orchestrated via `Makefile` and `scripts/`), and declarative **Kustomize** GitOps deployment via **ArgoCD** across isolated **`testing`** and **`production`** namespaces over trusted **`mkcert` HTTPS (`:443`)** on a **3-Node KinD** cluster.

![Donegal Mica MLOps Pipeline Architecture](end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data Ingestion & Prep<br/>(src/data/generate.py & clean.py)"] --> S2["02. Model Training<br/>(src/training/train.py -> MLflow @testing)"]
    S2 --> S3["03. Testing Namespace Gate<br/>(5-Check Gate -> MLflow @production)"]
    S3 --> S4["04. Production Namespace<br/>(2 Anti-Affinity Pods over HTTPS :443)"]
    S4 --> S5["05. Continuous Monitoring<br/>(Prometheus/Grafana, /monitor & Evidently)"]
    S5 -->|"Drift >= 30% -> Retrain"| S1
```

---

## 2. Modular Package Design, Dependencies & Portable Configuration
* **Single-Responsibility Python Subpackages (`src/`):**
  * `src/common/domain.py`: Stdlib-only feature bounds, canonical column order, golden Donegal property scenarios, and risk-tier rules (`LOW` `< 4.0`, `MODERATE` `4.0–6.99`, `HIGH` `>= 7.0`).
  * `src/data/{generate,clean}.py`: Stage 1A synthetic Donegal housing dataset generation and Stage 1B Pandera validation, median imputation, and leakage removal.
  * `src/training/{train,validate_gate}.py`: Stage 2 RandomForest training/CV/MLflow `@testing` registration/ONNX export and Stage 3C `testing` namespace 5-check gate & `@production` promotion.
  * `src/inference/{app,api,ui}.py`: Gunicorn WSGI factory (`src.inference.app:app`) composing the pure JSON REST API (`/predict`, `/health`, `/health/deep`) and Predictor Web UI (`GET /`).
  * `src/monitoring/{metrics,simulator,drift_cli}.py`: Prometheus `/metrics` exporter with pure-NumPy KS drift math, isolated `/monitor` Drift & Closed-Loop Retrain Simulator Blueprint, and Stage 4 Evidently CLI (`drift_cli.py`).
* **Split Dependencies (`requirements/`) & Container Build (`docker/Dockerfile`):**
  * `requirements/serving.txt` ships only the **5 lightweight runtime packages** (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`) inside the single-stage `python:3.11-slim` container (`docker/Dockerfile`), keeping image builds fast (~5s) and excluding training/compiler bloat (`scikit-learn`, `mlflow`, `evidently`, `pandera`).
  * `requirements/pipeline.txt` extends `-r serving.txt` with training, schema validation, MLflow, Evidently, and `pytest` packages for local `.venv` and GitHub Actions runners.
* **Centralized `.env` Portability (`.env.example` & `scripts/{common,configure_env}.sh`):** Repository identifiers (`GITHUB_USER`, `REPO_NAME`), Docker Hub settings (`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `IMAGE_NAME`), Kubernetes topology (`CLUSTER_NAME`, `TESTING_NAMESPACE`, `PRODUCTION_NAMESPACE`, `*.localtest.me` HTTPS hosts), and MLOps gates (`DATA_ROWS`, `MIN_R2`, `DRIFT_THRESHOLD`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME`) live in `.env`. Running `make configure` synchronizes all Kubernetes, Kustomize, KinD, and ArgoCD YAML manifests, while `make github-secrets` syncs GitHub Actions secrets/variables via `gh`.
* **Leakage Prevention & Data Contract (`src/data/clean.py`):** Deduplicates raw records (`data/raw/mica_houses.csv`) by `house_id`, masks invalid `-1.0` `crack_severity` entries, applies median imputation, and **drops `house_id` and `latent_exposure`** (an unobservable laboratory core-sample variable that would leak ground-truth risk) before enforcing a strict **Pandera** `DataFrameSchema` on `data/processed/clean_mica.csv` and emitting a deterministic SHA-256 hash.

---

## 3. Unified Semantic Versioning, Stock MLflow Registry & Multi-Namespace Serving
* **Stage 2 Training & `@testing` Registration (`src/training/train.py`):** Trains a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`) on an 80/20 split with 5-fold cross-validation (`CV R² = 0.9697 ± 0.0125`), enforces a holdout quality gate (`Holdout R² = 0.9454 >= MIN_R2`), logs diagnostic plots and `ModelSignature` to the in-cluster **stock MLflow v2 server** (`--serve-artifacts` on a Kubernetes PVC at `https://mlflow.localtest.me`), compiles the model to **ONNX** (`artifacts/model.onnx`), and registers the candidate version under `donegal-mica-api` with alias **`@testing`** and 3 concise tags (`semver: v1.2.<N>`, `release: v1.2.<N>-g<sha7>`, `image: l00204886/donegal-mica-api:v1.2.<N>-g<sha7>`).
* **Semantic Container Tagging (`scripts/pipeline.sh`):** `make docker-build-push` builds `docker/Dockerfile` baking `artifacts/model.onnx`, `artifacts/reference_data.csv`, and `artifacts/model_metadata.json`, and pushes all 3 tags (`v1.2.<N>-g<sha7>`, `v1.2.<N>`, `latest`) to Docker Hub (`make dockerhub-status` / `make k8s-status` verifies live OCI digests).
* **Stage 3C Pre-Production Validation in the `testing` Namespace (`src/training/validate_gate.py`):** Candidate builds deploy first via `k8s/overlays/testing` to the **`testing` namespace** (`1 replica` at `https://mica-test.localtest.me`). `make validate-testing` enforces **5 mandatory checks**:
  1. **Liveness & Deep Canary Probe:** Verifies `GET /health` (`200 OK`) and `GET /health/deep` (`200 OK`, `status == "healthy"`, live 2004 high-risk canary prediction in `[0.0, 10.0]`).
  2. **4 Donegal Golden Property Scenarios:** Calls `POST /predict` across all 4 historical Donegal profiles (*2004 Buncrana High-Risk* → `HIGH`, *2012 Letterkenny Moderate-Risk* → `MODERATE`, *1978 Safe Baseline* → `LOW`, *2023 Post-Regulation New Build* → `LOW`) and asserts strict monotonic risk ordering (`High > Moderate > Low`).
  3. **Negative Contract Rejection Gate:** Sends out-of-bounds input (`year_built: 1800`) to `POST /predict` and asserts `HTTP 400 Bad Request`.
  4. **Prometheus Telemetry Scrape:** Queries `GET /metrics` and verifies `mica_predictions_total` and `mica_prediction_latency_seconds` are exported.
  5. **Cryptographic Model Provenance Gate:** Verifies ONNX SHA-256 alignment between the baked `model.onnx` artifact and container metadata.
* **MLflow Promotion to `@production` & Exact-Tag `production` Rollout:** Only when all 5 checks pass does `validate_gate.py` log `testing_validation_report.json` into MLflow and transition the registered model alias from **`@testing` → `@production`**, unlocking `make promote-production` to promote the exact validated `newTag` from `k8s/overlays/testing` into `k8s/overlays/production` (`2` anti-affinity replicas across `worker` and `worker2` at `https://mica-prod.localtest.me`).

---

## 4. CI/CD, Dual-Overlay Kustomize GitOps & Observability / Retraining
* **GitHub Actions Workflows (Invoking Unified `Makefile` Targets with `requirements/*.txt` Pip Caching):**
  1. **Ingestion & Cleaning (`1-ingest-clean.yml` → `make ingest-clean && make test`):** Generates and cleans CSV data, verifies leakage removal, runs Pandera validation and the 4-stage env-driven `pytest` suite (`tests/test_pipeline.py`), and uploads `data/processed/clean_mica.csv`.
  2. **Training & `@testing` Registration (`2-train-register.yml` → `make train`):** Runs on the in-cluster self-hosted KinD runner pod (with automatic fallback to `ubuntu-latest`), trains the model, enforces `R² >= MIN_R2`, registers `@testing` in MLflow, and uploads `model.onnx`, `reference_data.csv`, and `model_metadata.json`.
  3. **Build, Validate in `testing` & Promote to `production` (`3-build-deploy.yml`):** Executes `make docker-build-push` → `make deploy-testing` → `make validate-testing` (`@testing` → `@production`) → `make promote-production` (pushing updated Kustomize overlays via an isolated `git worktree` to the dedicated `gitops` branch watched by ArgoCD).
  4. **Drift & Retraining (`4-drift-retrain.yml` → `make drift-retrain`):** Runs `src/monitoring/drift_cli.py` (**Evidently `DataDriftPreset`**) against `reference_data.csv` and `inference_logs.csv`, publishes `artifacts/drift_report.html`, and triggers `2-train-register.yml` via `gh workflow run` when drift $\ge$ `DRIFT_THRESHOLD` (`30%`).
* **3-Node KinD, Trusted HTTPS (`:443`) & Observability (`k8s/`):** `scripts/kind_cluster.sh` provisions a 3-node KinD cluster (`control-plane` pinned with `ingress-nginx` on `:80`/`:443` + `2` serving workers), generates `mkcert` SAN certificates (`secret/localtest-tls`), reconciles `donegal-mica-testing` and `donegal-mica-production` via **ArgoCD** (`https://argocd.localtest.me`), and runs **Prometheus** (`https://prometheus.localtest.me`), **Grafana** (`https://grafana.localtest.me`), and the interactive `/monitor` Drift & Auto-Retrain Simulator (`https://mica-prod.localtest.me/monitor`).

---

## 5. Branching Governance, Version Upgrades & Drift Retraining Lifecycle

* **Two-Branch Ruleset Model (`make github-rules`):**
  * **`main` (Code, Schema & `VERSION` `Major.Minor` Track):** Protected by `donegal-mica-main-protection` — blocks deletion and force-push, requires Pull Requests from `feature/*`, and requires Workflow 1 (`Generate, Clean, Validate & Test via Makefile`) to pass before merge.
  * **`gitops` (ArgoCD Deployment State Branch):** Protected by `donegal-mica-gitops-protection` — blocks deletion and force-push while allowing automated direct Kustomize commits from Workflow 3 (`GITHUB_TOKEN`) and CLI GitOps commands (`GITHUB_PAT`) without polluting `main` or triggering CI loops.
* **Three Coordinated Release & Rollback Flows (`v<MAJOR>.<MINOR>.<MODEL_VER>-g<SHA7>`):**
  1. **Manual Code / `Major.Minor` Upgrade:** Edit `VERSION` (e.g., `1.2` → `1.3`) or application code on `feature/*` → open PR to `main` (Workflow 1 gates PR) → merge triggers Workflow 1 → Workflow 2 (registers MLflow `vN+1` `@testing`) → Workflow 3 builds & pushes `v1.3.<N+1>-g<newsha>` to Docker Hub, deploys to `testing`, passes the 5-check gate (`@production`), and updates `gitops` `production` for ArgoCD rollout.
  2. **Automated Drift Retraining (`Patch` Upgrade on Same Code SHA):** When Evidently (Workflow 4) or `/monitor` detects feature drift $\ge 30\%$, it dispatches Workflow 2 (`trigger_reason=*drift*`). Stage 2 runs `generate.py --drift-cohort 120` → `clean.py` (appending 120 newly surveyed coastal properties validated by Pandera, producing a new `dataset_sha256`), compiles a new `model.onnx` + adapted `reference_data.csv`, and registers MLflow `vN+1` (`@testing`). Workflow 3A pushes `v1.2.<N+1>-g<sha7>` to Docker Hub **before** Stages 3B/3D update `newTag` on `gitops`, ensuring ArgoCD swaps `testing` then `production` pods with zero `ImagePullBackOff`.
  3. **Manual GitOps Pin / Instant Rollback:** Run `IMAGE_TAG=v1.2.1-g7a498c7 make promote-production` (or `deploy-testing`). `scripts/pipeline.sh` verifies the manifest exists on Docker Hub via the OCI Registry v2 API, commits the pinned `newTag` to `origin/gitops`, and lets ArgoCD roll back the pods in seconds without retraining.
