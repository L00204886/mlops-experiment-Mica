# Donegal Mica Structural Risk MLOps Platform

An end-to-end, reproducible MLOps platform in Python for **Donegal Defective Concrete Blocks (Mica) Structural Risk Prediction**, engineered to satisfy and exceed every criterion of the ATU MLOps Assessment Specification.

---

## 1. Architectural Overview

The platform implements all **6 core MLOps stages** — **Data Acquisition & Preprocessing**, **Model Training & Testing**, **Model Deployment**, **Continuous Integration (CI)**, **Continuous Delivery (CD)**, and **Continuous Training & Monitoring (CT/CM)** — using **CSV-backed immutable pipeline artifacts**, **Pandera** data contracts, **MLflow** lineage tracking, a **Model-Baked ONNX Runtime Flask container**, **Evidently** drift monitoring, **Prometheus** metrics, **GitHub Actions**, **Docker Hub**, and **ArgoCD GitOps** on a local **KinD (Kubernetes in Docker)** cluster.

> **Full Visual Architecture & Execution Flow Diagrams:** See [`diagrams/end_to_end_mlops_architecture.md`](diagrams/end_to_end_mlops_architecture.md), [`diagrams/end_to_end_mlops_architecture.svg`](diagrams/end_to_end_mlops_architecture.svg), and [`diagrams/cicd_gitops_flow.svg`](diagrams/cicd_gitops_flow.svg).

### 1.1 End-to-End System & 3-Node KinD Kubernetes Architecture Blueprint

![End-to-End MLOps Architecture & Execution Boundaries](diagrams/end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    classDef stage1 fill:#eff6ff,stroke:#1d4ed8,stroke-width:2px,color:#1e3a8a
    classDef stage2 fill:#eef2ff,stroke:#4338ca,stroke-width:2px,color:#312e81
    classDef stage3 fill:#ecfdf5,stroke:#047857,stroke-width:2px,color:#064e3b
    classDef stage4 fill:#fffbeb,stroke:#b45309,stroke-width:2px,color:#78350f
    classDef artifact fill:#ffffff,stroke:#334155,stroke-width:2px,stroke-dasharray: 5 3,color:#0f172a
    classDef gate fill:#fff1f2,stroke:#be123c,stroke-width:2px,color:#881337

    subgraph S1["1. Data Engineering & Contracts (make ingest-clean)"]
        GEN["src/generate_data.py<br/>500 Houses + Injected Defects<br/>(15 NaN, 10 -1.0 crack, 5 dupes)"]:::stage1
        RAW[("data/raw/mica_houses.csv<br/>505 Raw Rows • 9 Cols")]:::artifact
        CLEAN["src/clean_preprocess.py<br/>• Dedupe & Median Impute<br/>• DROP house_id & latent_exposure<br/>• Pandera CLEAN_MICA_SCHEMA"]:::stage1
        PROC[("data/processed/clean_mica.csv<br/>500 Validated Rows × 7 Cols<br/>SHA-256: eca9b909...674c")]:::artifact
        GEN --> RAW --> CLEAN --> PROC
    end

    subgraph S2["2. Training, MLflow v2 & Model-Baked Image (make train / docker-build-push)"]
        TRAIN["src/train.py (Hybrid In-Cluster Runner)<br/>RandomForestRegressor (80/20 + 5-Fold CV)<br/>n_estimators=200, max_depth=12"]:::stage2
        GATE{"Quality Gate<br/>Holdout R² >= 0.80?<br/>(Actual: 0.9454)"}:::gate
        MLFLOW[("Standalone MLflow v2 Server (PVC)<br/>mlflow.localtest.me:8080<br/>mlflow.data • ModelSignature • @champion")]:::artifact
        ONNX[("Immutable Artifacts<br/>• artifacts/model.onnx (opset=15)<br/>• artifacts/reference_data.csv")]:::artifact
        DOCKER["Multi-Stage Dockerfile<br/>Bakes model.onnx + reference_data.csv<br/>l00204886/donegal-mica-api:&lt;git-sha&gt;"]:::stage2
        TRAIN --> GATE
        GATE -->|"Pass"| MLFLOW
        GATE -->|"Pass"| ONNX --> DOCKER
    end

    subgraph S3["3. Kustomize GitOps & 3-Node KinD Cluster (make gitops-promote / kind-bootstrap)"]
        KUST["scripts/pipeline.sh gitops-promote<br/>Updates newTag in Kustomize:<br/>k8s/overlays/kind/kustomization.yaml<br/>Commits to main with [skip ci]"]:::stage3
        ARGO["ArgoCD GitOps Controller<br/>argocd.localtest.me:8080<br/>Auto-Sync • Prune • Self-Heal"]:::stage3
        KIND["3-Node KinD: donegal-mica-mlops<br/>• control-plane: NGINX Ingress (:8080)<br/>• worker & worker2: 2x Anti-Affinity Pods<br/>• mlops-infra: MLflow + Runner Pod"]:::stage3
        KUST --> ARGO --> KIND
    end

    subgraph S4["4. Canary Probes, Telemetry & CT Loop (make drift-retrain)"]
        API["Flask + ONNX Service (src/app.py)<br/>• GET / (Tailwind UI + 4 Presets)<br/>• POST /predict (ONNX Inference)<br/>• GET /health (Liveness Probe)<br/>• GET /health/deep (Canary Probe: 8.61)"]:::stage4
        LOGS[("Telemetry & Logs<br/>• data/inference_logs.csv<br/>• Prometheus GET /metrics")]:::artifact
        DRIFT["src/drift_monitor.py (Evidently AI)<br/>DataDriftPreset (Threshold >= 30%)<br/>Generates artifacts/drift_report.html"]:::gate
        API --> LOGS --> DRIFT
    end

    PROC -->|"cleaned-mica-dataset"| TRAIN
    DOCKER -->|"Push SHA & Promote"| KUST
    DOCKER -.->|"Container Image"| KIND
    KIND -->|"mica.localtest.me:8080"| API
    ONNX -.->|"400 Baseline Rows"| DRIFT
    DRIFT ==>|"DRIFT_DETECTED=true<br/>gh workflow run 2-train-register.yml"| TRAIN
```

### 1.2 GitHub Actions CI/CD/CT Workflow Topology & Branching Strategy

![GitHub Actions CI/CD/CT & Branching Flow](diagrams/cicd_gitops_flow.svg)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant Feat as feature/* Branch
    participant Main as main Branch (GitOps Truth)
    participant GHA as Cloud Runners (WF1 & WF3)
    participant Runner as In-Cluster KinD Runner (WF2 & WF4)
    participant MLflow as In-Cluster MLflow v2
    participant Hub as Docker Hub Registry
    participant Argo as ArgoCD + 3-Node KinD Cluster

    Dev->>Feat: git push origin feature/donegal-mica-mlops-pipeline
    Feat->>GHA: Trigger WF1 (1-ingest-clean.yml)
    Note over GHA: make install -> make ingest-clean -> make test<br/>Drops house_id & latent_exposure, validates Pandera, runs 8/8 pytest
    GHA-->>Feat: Upload cleaned-mica-dataset & Pass PR Gate

    Dev->>Main: Merge Pull Request into main
    Main->>GHA: Trigger WF1 on main -> Chained workflow_run WF2 (2-train-register.yml)
    GHA->>Runner: Dispatch to [self-hosted, mlops-kind] (or Cloud Fallback)
    Note over Runner: make train (scripts/pipeline.sh train)<br/>RandomForest R² = 0.9454 >= 0.80 Gate, 5-Fold CV, skl2onnx Export
    Runner->>MLflow: Log mlflow.data, plots, ModelSignature & register @champion

    Runner->>GHA: Chained workflow_run WF3 (3-build-deploy.yml)
    Note over GHA: make docker-build-push (scripts/pipeline.sh docker-build-push)<br/>Bakes model.onnx + reference_data.csv into container
    GHA->>Hub: Push l00204886/donegal-mica-api:<git-sha> & :latest
    GHA->>Main: make gitops-promote (scripts/pipeline.sh gitops-promote)<br/>Patch k8s/overlays/kind/kustomization.yaml newTag & commit [skip ci]

    Main->>Argo: ArgoCD detects Kustomize manifest change on main
    Argo->>Argo: Rolling update across worker & worker2 (Pod Anti-Affinity)
    Note over Argo: Kubernetes Readiness Probe calls GET /health/deep<br/>Executes 2004 High-Risk ONNX Canary Prediction (Score 8.61 in ~0.12ms)

    loop Weekly Cron (0 2 * * 1) or Manual Dispatch (4-drift-retrain.yml)
        Argo-->>Runner: Live / Simulated Feature Distribution vs artifacts/reference_data.csv
        Note over Runner: make drift-retrain (scripts/pipeline.sh drift-retrain)<br/>Evidently DataDriftPreset -> drift_report.html
        alt Drift Share >= 30% (DRIFT_DETECTED=true)
            Runner->>Runner: gh workflow run 2-train-register.yml --ref main (Automated CT Retraining)
        end
    end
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
├── Makefile                     # Unified entrypoint for local dev, KinD lifecycle, and GitHub Actions
├── scripts/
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
│   ├── argocd-app.yaml          # ArgoCD Application manifest watching `k8s/overlays/kind` on main
│   ├── base/
│   │   ├── kustomization.yaml   # Base Kustomize configuration (Deployment, ClusterIP Service, Ingress)
│   │   ├── deployment.yaml      # Multi-node Deployment (2 replicas pinned to worker nodes + anti-affinity)
│   │   ├── service.yaml         # Internal ClusterIP Service (port 5000)
│   │   └── ingress.yaml         # NGINX Ingress routing `/` on localhost:8080 & mica.localtest.me:8080
│   ├── overlays/
│   │   └── kind/
│   │       └── kustomization.yaml # KinD cluster Kustomize overlay reconciled by ArgoCD
│   └── infra/
│       ├── kustomization.yaml   # Infrastructure Kustomize manifest
│       ├── mlflow.yaml          # Standalone MLflow v2 server (`--serve-artifacts` + SQLite + PVC + Ingress)
│       ├── github-runner.yaml   # In-Cluster GitHub Actions self-hosted runner pod (`kind-cluster` label)
│       └── argocd-ingress.yaml  # NGINX Ingress exposing ArgoCD UI at `http://argocd.localtest.me:8080`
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

### Build Model-Baked Docker Container & Deploy to 3-Node KinD Cluster via NGINX Ingress

```bash
# 1. Build (and optionally push) the Model-Baked ONNX Docker image
make docker-build-push

# 2. Provision the 3-node KinD cluster (1 control-plane + 2 workers), install ingress-nginx,
#    load the image onto all nodes, and apply Kustomize overlays (`kubectl apply -k k8s/overlays/kind`)
make kind-deploy
```

Once deployed in the 3-node KinD cluster:
- The **control-plane** node (`donegal-mica-mlops-control-plane`, labeled `ingress-ready=true`) hosts the **NGINX Ingress Controller** mapped to host port `8080` (`containerPort 80 -> hostPort 8080`).
- The **2 worker nodes** (`donegal-mica-mlops-worker` and `donegal-mica-mlops-worker2`, labeled `mlops.atu.ie/role=serving-worker`) each run **1 replica** of `donegal-mica-api` (enforced via `nodeSelector`, `topologySpreadConstraints`, and `podAntiAffinity`).
- Traffic enters through **NGINX Ingress** (`k8s/base/ingress.yaml`) → internal `ClusterIP` Service (`k8s/base/service.yaml`) → worker pods at **http://localhost:8080** (or **http://mica.localtest.me:8080**).

---
