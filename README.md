# Donegal Mica Structural Risk MLOps Platform

An end-to-end, reproducible MLOps platform in Python for **Donegal Defective Concrete Blocks (Mica) Structural Risk Prediction**, engineered to satisfy and exceed every criterion of the ATU MLOps Assessment Specification.

---

## 1. Architectural Overview

The platform implements all **6 core MLOps stages** — **Data Acquisition & Preprocessing**, **Model Training & Testing**, **Model Deployment**, **Continuous Integration (CI)**, **Continuous Delivery (CD)**, and **Continuous Training & Monitoring (CT/CM)** — using **CSV-backed immutable pipeline artifacts**, **Pandera** data contracts, **MLflow** lineage tracking, a **Model-Baked ONNX Runtime Flask container**, **Evidently** drift monitoring, **Prometheus** metrics, **GitHub Actions**, **Docker Hub**, and **ArgoCD GitOps** on a local **KinD (Kubernetes in Docker)** cluster.

> **High-Level Architecture Diagram:** See [`diagrams/end_to_end_mlops_architecture.svg`](diagrams/end_to_end_mlops_architecture.svg) and [`diagrams/end_to_end_mlops_architecture.md`](diagrams/end_to_end_mlops_architecture.md).

![Donegal Mica MLOps Pipeline Architecture](diagrams/end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data Ingestion & Prep<br/>(Pandera & Leakage Drop)"] --> S2["02. Model Training<br/>(MLflow @candidate & ONNX)"]
    S2 --> S3["03. Testing Namespace Gate<br/>(4-Gate Check -> MLflow @production)"]
    S3 --> S4["04. Production Namespace<br/>(2 Anti-Affinity Pods on KinD)"]
    S4 --> S5["05. Continuous Monitoring<br/>(Canary Probe & Evidently Drift)"]
    S5 -->|"Drift >= 30% -> Retrain"| S1
```

### Key Architectural Decisions

- **CSV-Only Storage (No Databases):** All pipeline stages use deterministic CSV files (`data/raw/mica_houses.csv`, `data/processed/clean_mica.csv`, `artifacts/reference_data.csv`, and `data/inference_logs.csv`).
- **Strict Target Leakage Prevention:** `latent_exposure` (representing unobservable core-sample mineralogical mica content) is used to synthesize realistic ground-truth risk scores (`mica_risk_score`), and `house_id` is a record identifier. Both **`house_id` and `latent_exposure` are explicitly dropped** in `src/clean_preprocess.py` and verified absent by Pandera and `pytest`.
- **Model-Baked ONNX Container Pattern:** Rather than fetching pickle models over the network at pod startup (which creates cold-start latency and runtime failure points in local KinD clusters), the trained `RandomForestRegressor` is exported to **ONNX** (`artifacts/model.onnx`) and baked directly into the immutable Docker image (`l00204886/donegal-mica-api:<git-sha>`) alongside `artifacts/reference_data.csv`.
- **Canary Inference Readiness Probe (`GET /health/deep`):** Beyond a basic `/health` liveness endpoint, Kubernetes readiness probes call `/health/deep`, which verifies the ONNX Runtime session and executes a live synthetic canary prediction (`year_built=2004`, high-risk profile), asserting a finite score in `[0.0, 10.0]` and measuring canary latency in milliseconds.

---

## 2. Repository Structure

```text
.
├── .github/workflows/
│   ├── 1-ingest-clean.yml       # Stage 1 CI (ubuntu-latest): `make install`, `make ingest-clean`, `make test`
│   ├── 2-train-register.yml     # Stage 2 CT/CI (In-Cluster KinD Runner or fallback): `make train` -> live MLflow
│   ├── 3-build-deploy.yml       # Stage 3 CD (ubuntu-latest): `make docker-build-push` & `make gitops-promote`
│   └── 4-drift-retrain.yml      # Stage 4 CM/CT (In-Cluster KinD Runner or fallback): `make drift-retrain`
├── .env.example                 # Portable environment template (GitHub, Docker Hub, KinD, MLflow)
├── Makefile                     # Unified entrypoint (auto-loads .env / .env.example)
├── scripts/
│   ├── configure_env.sh         # Initializes .env, validates settings, syncs K8s YAMLs & GitHub Secrets
│   ├── pipeline.sh              # Consolidated MLOps pipeline executor (train, ensure-artifacts, docker, gitops, drift)
│   ├── kind_cluster.sh          # 3-Node KinD lifecycle manager (bootstrap, start, stop, restart, delete, runner)
│   └── k8s_status.sh            # Live Kubernetes node/pod/ingress status + URLs & credentials inspector
├── artifacts/
│   ├── model.onnx               # Exported ONNX model baked into container
│   └── reference_data.csv       # Training feature baseline for Evidently drift comparison
├── assignment/
│   ├── assignment-brief.md      # Assessment specification
│   └── mlops_assessment_report.md # 2-Page Formal Assessment Document
├── data/
│   ├── raw/mica_houses.csv      # 505 raw records (500 unique + injected NaNs, -1.0s, 5 duplicates)
│   └── processed/clean_mica.csv # 500 cleaned, imputed, leakage-free, Pandera-validated rows
├── k8s/
│   ├── argocd-app.yaml          # Dual ArgoCD Applications (`testing` & `production` namespaces)
│   ├── base/
│   │   ├── kustomization.yaml   # Base Kustomize configuration (Deployment, ClusterIP Service, Ingress)
│   │   ├── deployment.yaml      # Multi-node Deployment (2 replicas pinned to worker nodes + anti-affinity)
│   │   ├── service.yaml         # Internal ClusterIP Service (port 5000)
│   │   └── ingress.yaml         # NGINX Ingress routing `/` on localhost:8080 & mica.localtest.me:8080
│   ├── overlays/
│   │   ├── testing/
│   │   │   └── kustomization.yaml # Testing namespace overlay (1 replica, `mica-test.localtest.me:8080`)
│   │   ├── production/
│   │   │   └── kustomization.yaml # Production namespace overlay (2 replicas, `mica.localtest.me:8080`)
│   │   └── kind/
│   │       └── kustomization.yaml # Alias overlay pointing to production
│   └── infra/
│       ├── kustomization.yaml   # Infrastructure Kustomize manifest
│       ├── mlflow.yaml          # Standalone MLflow v2 server (`--serve-artifacts` + SQLite + PVC + Ingress)
│       ├── github-runner.yaml   # In-Cluster GitHub Actions self-hosted runner pod (`kind-cluster` label)
│       └── argocd-ingress.yaml  # NGINX Ingress exposing ArgoCD UI at `http://argocd.localtest.me:8080`
├── src/
│   ├── generate_data.py         # Synthetic Donegal Mica dataset generator with defect injection
│   ├── clean_preprocess.py      # Deduplication, median imputation, leakage drop, Pandera & SHA-256
│   ├── train.py                 # 80/20 train/test, RandomForest, MLflow (@candidate), R2 gate, ONNX export
│   ├── validate_testing_env.py  # 4-Gate Testing namespace validator & MLflow @production promoter
│   ├── drift_monitor.py         # Evidently DataDriftPreset report generator & drift trigger
│   ├── app.py                   # Flask + ONNX Runtime API + Prometheus metrics exporter
│   └── templates/index.html     # Responsive Tailwind UI with 4 Donegal presets & canary health tester
├── tests/
│   └── test_pipeline.py         # End-to-end pytest suite covering all pipeline stages, Kustomize & API endpoints
├── Dockerfile                   # Multi-stage python:3.11-slim build with Gunicorn entrypoint
├── kind-config.yaml             # Local KinD cluster port mappings (8080->30080, 8443->30443, 3000->30300)
└── requirements.txt             # Pinned Python dependencies
```

---

## 3. Portable `.env` Configuration & Quickstart (via `Makefile`)

All project identity, GitHub repository, Docker Hub registry, KinD cluster name, Ingress hostnames, and MLOps thresholds are centralized in **`.env`** (initialized from [`.env.example`](.env.example)). To move this platform to another GitHub account, Docker Hub namespace, or reuse it for a new project:

```bash
# 1. Create local .env from .env.example (git-ignored so tokens stay private)
make env-init

# 2. Edit .env (GITHUB_USER, REPO_NAME, DOCKERHUB_USERNAME, DOCKERHUB_TOKEN, IMAGE_NAME, CLUSTER_NAME)
#    Then synchronize all Kubernetes, Kustomize, KinD, and ArgoCD YAML manifests with one command:
make configure

# 3. (Optional) Push your .env variables and Docker Hub secrets directly to GitHub Actions via gh CLI:
make github-secrets
```

### Run the MLOps Pipeline Locally

All pipeline actions are exposed as single `make` targets (and every GitHub Actions workflow invokes these exact `make` targets):

```bash
# View all available Makefile targets
make help

# 1. Install dependencies into .venv
make install

# 2. Stage 1: Generate 500 synthetic Donegal housing rows (+ defects) & run Pandera cleaning
make ingest-clean

# 3. Stage 2: Train RandomForestRegressor, log to MLflow, enforce R2 >= 0.80 gate & export ONNX
make train

# 4. Run the automated pytest verification suite
make test

# 5. Stage 4: Run Evidently drift monitor (with simulated distribution shift)
make drift-check

# Or run the entire local pipeline (ingest-clean -> train -> test -> drift-check) in one command:
make all
```

### Launch the Flask + ONNX UI Locally

```bash
make serve
```

Open **http://localhost:5050** in your browser to test the 4 one-click Donegal property presets (*2004 Buncrana High-Risk*, *2012 Letterkenny Moderate-Risk*, *1978 Donegal Town Safe Baseline*, *2023 Post-Regulation New Build*) and click **"Run Advanced Health Check (`/health/deep`)"**.

---

## 4. Docker, Kustomize, KinD Kubernetes & ArgoCD Deployment

### Validate Rendered Kustomize Manifests

```bash
make kustomize-build
```

### Build Model-Baked Docker Container & Deploy to 3-Node KinD Cluster via NGINX Ingress

```bash
# 1. Build (and optionally push) the Model-Baked ONNX Docker image
make docker-build-push

# 2. Provision the 3-node KinD cluster (1 control-plane + 2 workers), install ingress-nginx,
#    load the image onto all nodes, and apply Kustomize overlays (`kubectl apply -k k8s/overlays/kind`)
make kind-deploy
```

Once deployed in the 3-node KinD cluster:
- The **control-plane** node (`donegal-mica-mlops-control-plane`, labeled `ingress-ready=true`) hosts the **NGINX Ingress Controller** mapped directly to standard host ports **`443` (HTTPS)** and **`80` (HTTP → HTTPS redirect)** with trusted `mkcert` / SAN wildcard TLS certificates (`*.localtest.me`).
- The **`testing` namespace** (`k8s/overlays/testing`, reconciled by ArgoCD app `donegal-mica-testing`) runs 1 candidate replica at **https://mica-test.localtest.me**, where `make validate-testing` (`src/validate_testing_env.py`) runs the 4-gate validation suite and promotes the MLflow Model Registry version from `@candidate` to **`@production` / `@champion`**.
- The **`production` namespace** (`k8s/overlays/production`, reconciled by ArgoCD app `donegal-mica-production`) runs **2 anti-affinity replicas** across `donegal-mica-mlops-worker` and `donegal-mica-mlops-worker2` at **https://mica-prod.localtest.me** (with **https://mica.localtest.me** and **https://localhost** aliases).
- The **MLflow UI** is served at **https://mlflow.localtest.me** and the **ArgoCD GitOps UI** is served at **https://argocd.localtest.me**.

---

## 5. Video Presentation Walkthrough Guide (Rubric Checklist)

Use this sequence during your live, unscripted camera demonstration to cover every marking requirement in [assignment-brief.md](assignment/assignment-brief.md):

1. **Architecture Diagram & Portable `.env` Setup (`diagrams/end_to_end_mlops_architecture.svg` & `.env.example`):**
   - Open `diagrams/end_to_end_mlops_architecture.svg` and point out **Zone 1 (GitHub Cloud & Docker Hub)** vs. **Zone 2 (Local 3-Node KinD Kubernetes Cluster)** and the **`.env` + `Makefile` portability layer** (`make configure` / `make github-secrets`).
2. **Use Case & Data Pipeline (`src/generate_data.py` & `src/clean_preprocess.py`):**
   - Explain the 6 input features (`year_built`, `supplier_risk`, `distance_to_risk_zone_km`, `rainfall_index`, `distance_to_coast_km`, `crack_severity`) and target `mica_risk_score` (`0`–`10`).
   - Show how `generate_data.py` injects 15 `NaN` rainfall rows, 10 `-1.0` crack severity rows, and 5 duplicates, and how `clean_preprocess.py` deduplicates, imputes medians, **drops `house_id` and `latent_exposure`** to prevent target leakage, validates the Pandera schema, and prints a SHA-256 dataset hash.
3. **Model Summary & MLflow `@candidate` Registration (`src/train.py`):**
   - Mention the model type (`RandomForestRegressor`, `n_estimators=200`, `max_depth=12`), inputs (6 float features), output (`mica_risk_score` `0.0`–`10.0`), and the `R² >= 0.80` quality gate (`Holdout R² = 0.9454`, `5-Fold CV R² = 0.9697`).
   - Show how `train.py` logs parameters, metrics, diagnostic plots, and dataset SHA-256 lineage to the in-cluster MLflow server (`http://mlflow.localtest.me:8080`), exports `artifacts/model.onnx`, and registers the new version as **`@candidate`**.
4. **Gated `testing` Namespace Validation & `@production` Promotion (`src/validate_testing_env.py` & `k8s/overlays/`):**
   - Walk through `src/validate_testing_env.py`: explain how candidate builds deploy first to the **`testing` namespace** (`http://mica-test.localtest.me:8080`), pass the **4 validation gates** (`/health/deep` canary check, 4 Donegal Golden Scenarios & tier ordering, HTTP 400 negative contract gate, and Prometheus `/metrics`), promote the MLflow model alias from `@candidate` to **`@production` / `@champion`**, and only then unlock promotion to the **`production` namespace** (`http://mica.localtest.me:8080`).
5. **Flask API, UI & GitHub Actions Workflows (`src/app.py` & `.github/workflows/`):**
   - Demonstrate the live UI (`http://localhost:8080`), clicking the 4 Donegal presets and the `/health/deep` canary button, then briefly show the 4 chained GitHub Actions workflows (`1-ingest-clean.yml` → `2-train-register.yml` → `3-build-deploy.yml` ← `4-drift-retrain.yml`) and the ArgoCD dashboard (`http://argocd.localtest.me:8080`).

