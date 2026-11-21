# Donegal Mica Structural Risk MLOps Platform

An end-to-end, reproducible MLOps platform in Python for **Donegal Defective Concrete Blocks (Mica) Structural Risk Prediction**, engineered to satisfy and exceed every criterion of the ATU MLOps Assessment Specification.

---

## 1. Architectural Overview

The platform implements all **6 core MLOps stages** — **Data Acquisition & Preprocessing**, **Model Training & Testing**, **Model Deployment**, **Continuous Integration (CI)**, **Continuous Delivery (CD)**, and **Continuous Training & Monitoring (CT/CM)** — using **CSV-backed immutable pipeline artifacts**, **Pandera** data contracts, **MLflow** lineage tracking, a **Model-Baked ONNX Runtime Flask container**, **Evidently** drift monitoring, **Prometheus** metrics, **GitHub Actions**, **Docker Hub**, and **ArgoCD GitOps** on a local **KinD (Kubernetes in Docker)** cluster.

```text
[Synthetic CSV Generator] -> (data/raw/mica_houses.csv)
         |
         v  Stage 1: Clean & Validate (Pandera + Leakage Removal)
(data/processed/clean_mica.csv + SHA-256 Lineage Hash)
         |
         v  Stage 2: Train & Export (RandomForest + MLflow + R2 >= 0.80 Gate + ONNX)
(artifacts/model.onnx + reference_data.csv) -> [GitHub Actions CI/CD]
         |                                             |
         |                                             v  Stage 3: Build & Push
         |                                  [Docker Hub: eamonfoy/donegal-mica-api]
         |                                             |
         |                                             v  GitOps Manifest Promotion
         |                                  [Git Repo: k8s/base/deployment.yaml]
         |                                             |
         |                                             v  Automated Sync & Self-Heal
         |                                  [ArgoCD -> Local KinD Cluster]
         |                                             |
         v                                             v
[Evidently Drift Check] <─── [Flask API (/, /predict, /health, /health/deep, /metrics)]
         |                                             ^
         └──── (If Drift > Threshold) ───> [Stage 4: Trigger Retraining Workflow]
```

### Key Architectural Decisions
- **CSV-Only Storage (No Databases):** All pipeline stages use deterministic CSV files (`data/raw/mica_houses.csv`, `data/processed/clean_mica.csv`, `artifacts/reference_data.csv`, and `data/inference_logs.csv`).
- **Strict Target Leakage Prevention:** `latent_exposure` (representing unobservable core-sample mineralogical mica content) is used to synthesize realistic ground-truth risk scores (`mica_risk_score`), and `house_id` is a record identifier. Both **`house_id` and `latent_exposure` are explicitly dropped** in `src/clean_preprocess.py` and verified absent by Pandera and `pytest`.
- **Model-Baked ONNX Container Pattern:** Rather than fetching pickle models over the network at pod startup (which creates cold-start latency and runtime failure points in local KinD clusters), the trained `RandomForestRegressor` is exported to **ONNX** (`artifacts/model.onnx`) and baked directly into the immutable Docker image (`eamonfoy/donegal-mica-api:<git-sha>`) alongside `artifacts/reference_data.csv`.
- **Canary Inference Readiness Probe (`GET /health/deep`):** Beyond a basic `/health` liveness endpoint, Kubernetes readiness probes call `/health/deep`, which verifies the ONNX Runtime session and executes a live synthetic canary prediction (`year_built=2004`, high-risk profile), asserting a finite score in `[0.0, 10.0]` and measuring canary latency in milliseconds.

---

## 2. Repository Structure

```text
.
├── .github/workflows/
│   ├── 1-ingest-clean.yml       # Stage 1 CI: Calls `make install`, `make ingest-clean`, `make test`
│   ├── 2-train-register.yml     # Stage 2 CT/CI: Calls `make train` (MLflow lineage, R2>=0.80 gate, ONNX export)
│   ├── 3-build-deploy.yml       # Stage 3 CD: Calls `make docker-build-push` & `make gitops-promote` (Kustomize)
│   └── 4-drift-retrain.yml      # Stage 4 CM/CT: Calls `make drift-retrain` -> dispatches Stage 2 on drift
├── Makefile                     # Unified entrypoint used identically by local dev and GitHub Actions
├── scripts/
│   ├── train_pipeline.sh        # Ensures cleaned dataset exists and runs Stage 2 training + ONNX export
│   ├── ensure_artifacts.sh      # Ensures model.onnx and reference_data.csv exist before Docker build/drift check
│   ├── docker_build_push.sh     # Builds model-baked Docker image and pushes to Docker Hub when secrets exist
│   ├── gitops_promote.sh        # Updates image tag in Kustomize overlays, validates via kubectl kustomize & commits
│   ├── drift_check_retrain.sh   # Runs Evidently drift report and dispatches 2-train-register.yml via gh CLI
│   └── kind_deploy.sh           # Creates KinD cluster, loads image, and applies Kustomize overlays (`kubectl apply -k`)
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
│   ├── argocd-app.yaml          # ArgoCD Application manifest watching `k8s/overlays/kind` on main
│   ├── base/
│   │   ├── kustomization.yaml   # Base Kustomize configuration (resources + image tags)
│   │   ├── deployment.yaml      # Kubernetes Deployment (2 replicas, /health & /health/deep probes)
│   │   ├── service.yaml         # NodePort Service (5000 -> 30080)
│   │   └── servicemonitor.yaml  # Prometheus ServiceMonitor scraping /metrics
│   ├── overlays/
│   │   └── kind/
│   │       └── kustomization.yaml # KinD cluster Kustomize overlay reconciled by ArgoCD
│   └── infra/
│       ├── kustomization.yaml   # Infrastructure Kustomize manifest
│       └── minio-mlflow.yaml    # Optional in-cluster MinIO & MLflow tracking manifests
├── src/
│   ├── generate_data.py         # Synthetic Donegal Mica dataset generator with defect injection
│   ├── clean_preprocess.py      # Deduplication, median imputation, leakage drop, Pandera & SHA-256
│   ├── train.py                 # 80/20 train/test, RandomForest, MLflow, R2 gate, skl2onnx export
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

## 3. Quickstart: Local Execution & Testing (via `Makefile`)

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

### Build Model-Baked Docker Container & Deploy to KinD via Kustomize
```bash
# 1. Build (and optionally push) the Model-Baked ONNX Docker image
make docker-build-push

# 2. Create the KinD cluster, load the image, and apply Kustomize overlays (`kubectl apply -k k8s/overlays/kind`)
make kind-deploy
```
Once deployed in KinD, the Flask UI and API are accessible at **http://localhost:8080** (`NodePort 30080`).

---

## 5. Video Presentation Walkthrough Guide (Rubric Checklist)

Use this sequence during your live, unscripted camera demonstration to cover every marking requirement in [assignment-brief.md](file:///Users/eamonfoy/Documents/ATU/bigdata-architecture/mlops-experiment-Mica/assignment/assignment-brief.md):

1. **Use Case & Data Pipeline (`src/generate_data.py` & `src/clean_preprocess.py`):**
   - Explain the 6 input features (`year_built`, `supplier_risk`, `distance_to_risk_zone_km`, `rainfall_index`, `distance_to_coast_km`, `crack_severity`) and target `mica_risk_score` (`0`–`10`).
   - Show how `generate_data.py` injects 15 `NaN` rainfall rows, 10 `-1.0` crack severity rows, and 5 duplicates.
   - Show how `clean_preprocess.py` deduplicates, imputes medians, **drops `house_id` and `latent_exposure`** to prevent target leakage, validates the `CLEAN_MICA_SCHEMA` Pandera contract, and prints a SHA-256 dataset hash.
2. **Model Summary & MLflow Lineage (`src/train.py`):**
   - Mention the model type (`RandomForestRegressor`, `n_estimators=200`, `max_depth=12`), inputs (6 float features), output (`mica_risk_score` `0.0`–`10.0`), and the `R2 >= 0.80` quality gate (`R2 ~ 0.96`).
   - Show how `train.py` logs parameters, metrics (`RMSE`, `MAE`, `R2`), and the dataset SHA-256 tag to MLflow, then exports `artifacts/model.onnx` and `artifacts/reference_data.csv`.
3. **Flask API, UI & Canary Health (`src/app.py` & `src/templates/index.html`):**
   - Walk through `src/app.py`: explain how `onnxruntime.InferenceSession` loads `artifacts/model.onnx` once, how `/predict` validates bounds, logs to `data/inference_logs.csv`, and increments Prometheus counters, and how `/health/deep` runs a live canary prediction.
   - Demonstrate the live UI in the browser using the 4 Donegal preset buttons and `/health/deep` button.
4. **GitHub Actions CI/CD & CT Workflows (`.github/workflows/`):**
   - Walk through each of the 4 YAML files (`1-ingest-clean.yml`, `2-train-register.yml`, `3-build-deploy.yml`, `4-drift-retrain.yml`) and `src/drift_monitor.py` (Evidently drift report + exit code / `$GITHUB_OUTPUT` flag triggering `gh workflow run 2-train-register.yml`).
5. **Deployment Architecture (`Dockerfile`, `kind-config.yaml`, `k8s/`):**
   - Explain the multi-stage **Model-Baked ONNX Container** in `Dockerfile`, the Kubernetes `Deployment` liveness (`/health`) and readiness (`/health/deep`) probes, the `NodePort` service mapping (`30080 -> 8080`), and ArgoCD GitOps reconciliation (`k8s/argocd-app.yaml`).
