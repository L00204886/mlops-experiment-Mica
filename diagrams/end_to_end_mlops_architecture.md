# Donegal Mica Structural Risk MLOps Platform — End-to-End Architecture & Execution Flow

This document provides the visual reference diagrams for the **Donegal Mica Structural Risk MLOps Platform**, explicitly mapping **where every stage executes** across:
1. **GitHub Source Control & GitOps Trunk (`L00204886/mlops-experiment-Mica`)**
2. **GitHub Actions Cloud Runners (`ubuntu-latest`)** — Stage 1 (Ingestion/Cleaning/Pytest) & Stage 3 (Docker Build/Push & Kustomize GitOps Promotion)
3. **Hybrid In-Cluster Self-Hosted GitHub Runner Pod (`KinD namespace: mlops-infra`)** — Stage 2 (Model Training, MLflow Lineage/Registry & ONNX Export) & Stage 4 (Evidently Drift Monitoring & Automated Retraining Trigger)
4. **3-Node KinD Kubernetes Cluster (`1 control-plane` + `2 serving-worker` nodes)** — NGINX Ingress Controller, Standalone MLflow Server (`--serve-artifacts`), ArgoCD GitOps Control Plane, and the 2 anti-affinity `donegal-mica-api` ONNX Runtime Flask replicas.

![End-to-End MLOps Architecture & Execution Boundaries](end_to_end_mlops_architecture.svg)

![GitHub Actions CI/CD/CT Workflow Topology & Branching Strategy](cicd_gitops_flow.svg)

---

## 1. Master End-to-End Architecture & Execution Boundaries (Mermaid Flowchart)

```mermaid
flowchart TB
    %% Styling Definitions
    classDef gitNode fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc
    classDef cloudNode fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc
    classDef runnerNode fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#f8fafc
    classDef mlflowNode fill:#4c1d95,stroke:#c084fc,stroke-width:2px,color:#f8fafc
    classDef argoNode fill:#7c2d12,stroke:#fb923c,stroke-width:2px,color:#f8fafc
    classDef k8sNode fill:#0f172a,stroke:#22d3ee,stroke-width:2px,color:#f8fafc
    classDef artifactNode fill:#334155,stroke:#94a3b8,stroke-width:1.5px,stroke-dasharray: 4 4,color:#f1f5f9

    %% =========================================================================
    %% ZONE 1: DEVELOPER & GITHUB SOURCE OF TRUTH
    %% =========================================================================
    subgraph ZONE_GIT["1. Developer Workstation & GitHub Repository (L00204886/mlops-experiment-Mica)"]
        direction LR
        DEV["Developer Workstation<br/>Unified Makefile + scripts/pipeline.sh"]:::gitNode
        FEAT["Branch: feature/*<br/>Pull Request Validation"]:::gitNode
        MAIN["Branch: main (Production Trunk)<br/>Code + k8s/overlays/kind/kustomization.yaml"]:::gitNode
        DEV -->|"git push"| FEAT
        FEAT -->|"PR Merge"| MAIN
    end

    %% =========================================================================
    %% ZONE 2: GITHUB ACTIONS CLOUD RUNNERS (ubuntu-latest)
    %% =========================================================================
    subgraph ZONE_CLOUD["2. GitHub Actions Cloud Runners (Runs on: ubuntu-latest)"]
        direction TB
        subgraph STG1["Workflow 1: 1-ingest-clean.yml (make ingest-clean && make test)"]
            GEN["src/generate_data.py<br/>500 Donegal houses + 5 duplicates<br/>+ 15 NaN rainfall + 10 (-1.0) crack defects"]:::cloudNode
            CLEAN["src/clean_preprocess.py<br/>Deduplicate, Median Impute,<br/>DROP house_id & latent_exposure (Leakage)<br/>Pandera DataFrameSchema + SHA-256 Hash"]:::cloudNode
            PYTEST["pytest -v (tests/test_pipeline.py)<br/>8/8 Unit, Contract, ONNX & API Tests"]:::cloudNode
            ART_CLEAN[("GitHub Artifact:<br/>cleaned-mica-dataset<br/>(data/processed/clean_mica.csv)")]:::artifactNode
            GEN --> CLEAN --> PYTEST --> ART_CLEAN
        end

        subgraph STG3["Workflow 3: 3-build-deploy.yml (make docker-build-push && make gitops-promote)"]
            DOCKER["Multi-Stage Dockerfile Build<br/>Bakes artifacts/model.onnx +<br/>artifacts/reference_data.csv into image"]:::cloudNode
            GITOPS_SH["scripts/pipeline.sh gitops-promote<br/>Updates newTag in Kustomize overlays<br/>Validates via kubectl kustomize"]:::cloudNode
            DOCKER --> GITOPS_SH
        end
    end

    %% =========================================================================
    %% ZONE 3: EXTERNAL CONTAINER REGISTRY
    %% =========================================================================
    subgraph ZONE_HUB["3. Docker Hub Container Registry"]
        DHUB[("Docker Hub:<br/>l00204886/donegal-mica-api:git-sha<br/>& :latest (Model-Baked ONNX Image)")]:::artifactNode
    end

    %% =========================================================================
    %% ZONE 4: 3-NODE KIND KUBERNETES CLUSTER (donegal-mica-mlops)
    %% =========================================================================
    subgraph ZONE_KIND["4. Local 3-Node KinD Kubernetes Cluster (donegal-mica-mlops)"]
        direction TB

        %% Control Plane Node
        subgraph NODE_CP["Node 1: donegal-mica-mlops-control-plane (label: ingress-ready=true)"]
            INGRESS["NGINX Ingress Controller (namespace: ingress-nginx)<br/>Host Ports 8080 (HTTP) & 8443 (HTTPS)<br/>Routes: mica.localtest.me | mlflow.localtest.me | argocd.localtest.me"]:::k8sNode
        end

        %% MLOps Infra Namespace
        subgraph NS_INFRA["Namespace: mlops-infra (Scheduled on Worker Nodes)"]
            direction LR
            subgraph RUNNER_POD["In-Cluster Self-Hosted Runner Pod (github-actions-runner)"]
                direction TB
                STG2["Workflow 2: 2-train-register.yml (make train)<br/>Runs on: [self-hosted, mlops-kind] (fallback: ubuntu-latest)<br/>src/train.py: 80/20 Split, RandomForestRegressor,<br/>5-Fold CV, Quality Gate (R² >= 0.80), skl2onnx Export"]:::runnerNode
                STG4["Workflow 4: 4-drift-retrain.yml (make drift-retrain)<br/>Runs on: [self-hosted, mlops-kind] (Cron / Dispatch)<br/>src/drift_monitor.py: Evidently DataDriftPreset<br/>Compares reference_data.csv vs live/simulated data"]:::runnerNode
            end

            ART_ONNX[("GitHub & Cluster Artifacts:<br/>artifacts/model.onnx (opset 15)<br/>artifacts/reference_data.csv<br/>artifacts/drift_report.html")]:::artifactNode

            MLFLOW["Standalone MLflow Server (mlflow-tracking:5000)<br/>SQLite Backend + PVC (--serve-artifacts)<br/>- Experiment: donegal-mica-risk-prediction<br/>- Dataset Lineage (mlflow.data) & ModelSignature<br/>- Plots: Feature Importance & Residuals<br/>- Registry: donegal-mica-rf-onnx (@champion / @production)"]:::mlflowNode

            STG2 -->|"HTTP REST + Artifact Proxy"| MLFLOW
            STG2 -->|"Exports"| ART_ONNX
            ART_ONNX -->|"Baseline CSV"| STG4
        end

        %% ArgoCD Namespace
        subgraph NS_ARGO["Namespace: argocd (GitOps Control Plane)"]
            ARGOCD["ArgoCD Application: donegal-mica-risk-platform<br/>Watches: k8s/overlays/kind on branch main<br/>Automated Sync: prune=true, selfHeal=true"]:::argoNode
        end

        %% Default Serving Namespace across 2 Worker Nodes
        subgraph NS_DEFAULT["Namespace: default — Anti-Affinity Distributed Serving Across 2 Worker Nodes"]
            direction LR
            subgraph NODE_W1["Node 2: donegal-mica-mlops-worker (role=serving-worker)"]
                POD1["PodReplica 1: donegal-mica-api<br/>Gunicorn + Flask + ONNX Runtime CPU<br/>- GET / (Tailwind Donegal Presets UI)<br/>- POST /predict (ONNX Inference + CSV Log)<br/>- GET /health (Liveness)<br/>- GET /health/deep (Canary 2004 House Probe)<br/>- GET /metrics (Prometheus)"]:::k8sNode
            end
            subgraph NODE_W2["Node 3: donegal-mica-mlops-worker2 (role=serving-worker)"]
                POD2["PodReplica 2: donegal-mica-api<br/>Gunicorn + Flask + ONNX Runtime CPU<br/>- Baked /app/artifacts/model.onnx<br/>- Baked /app/artifacts/reference_data.csv<br/>- Logs to /app/data/inference_logs.csv"]:::k8sNode
            end
        end
    end

    %% =========================================================================
    %% CROSS-ZONE PIPELINE FLOWS
    %% =========================================================================
    FEAT -->|"Push / PR Trigger"| STG1
    MAIN -->|"Push Trigger"| STG1
    ART_CLEAN -->|"workflow_run download-artifact"| STG2
    ART_ONNX -->|"workflow_run download-artifact"| DOCKER
    DOCKER -->|"docker push"| DHUB
    GITOPS_SH -->|"git commit [skip ci]"| MAIN
    MAIN -->|"Git Poll / Webhook"| ARGOCD
    DHUB -->|"Container Image Pull"| POD1
    DHUB -->|"Container Image Pull"| POD2
    ARGOCD -->|"kubectl apply -k k8s/overlays/kind"| POD1
    ARGOCD -->|"kubectl apply -k k8s/overlays/kind"| POD2
    INGRESS -->|"mica.localtest.me:8080"| POD1
    INGRESS -->|"mica.localtest.me:8080"| POD2
    INGRESS -->|"mlflow.localtest.me:8080"| MLFLOW
    INGRESS -->|"argocd.localtest.me:8080"| ARGOCD
    POD1 -.->|"data/inference_logs.csv"| STG4
    STG4 ==>|"If Drift >= 30%: gh workflow run 2-train-register.yml"| STG2
```

---

## 2. CI/CD, GitOps & Continuous Training Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant Git as GitHub Repo (main / feature/*)
    participant GHA1 as Workflow 1 (Cloud: ubuntu-latest)
    participant Runner as Workflow 2 & 4 (In-Cluster KinD Runner)
    participant MLflow as In-Cluster MLflow Server (mlops-infra)
    participant GHA3 as Workflow 3 (Cloud: ubuntu-latest)
    participant Hub as Docker Hub (l00204886/donegal-mica-api)
    participant Argo as ArgoCD (argocd namespace)
    participant K8s as KinD Workers 1 & 2 (donegal-mica-api)

    Dev->>Git: Push code / open PR on feature/* or main
    Git->>GHA1: Trigger 1-ingest-clean.yml
    GHA1->>GHA1: make ingest-clean (generate_data.py -> clean_preprocess.py)
    Note over GHA1: Drops house_id & latent_exposure<br/>Validates Pandera schema & SHA-256 hash
    GHA1->>GHA1: make test (pytest -v: 8/8 passing)
    GHA1->>Git: Upload artifact: cleaned-mica-dataset

    Git->>Runner: workflow_run triggers 2-train-register.yml
    Runner->>Runner: make train (src/train.py: 80/20 split + 5-Fold CV)
    Note over Runner: Enforces Quality Gate: Holdout R² >= 0.80 (R²=0.9454)
    Runner->>Runner: skl2onnx export (artifacts/model.onnx + reference_data.csv)
    Runner->>MLflow: Log params, CV metrics, mlflow.data, plots, ModelSignature
    Runner->>MLflow: Register donegal-mica-rf-onnx & set @champion / @production aliases
    Runner->>Git: Upload artifact: mica-onnx-model-artifacts

    Git->>GHA3: workflow_run triggers 3-build-deploy.yml
    GHA3->>GHA3: Download model.onnx & reference_data.csv
    GHA3->>Hub: make docker-build-push (Bake ONNX into multi-stage image)
    GHA3->>Git: make gitops-promote (Update newTag in k8s/overlays/kind & commit [skip ci])

    Argo->>Git: Detect Kustomize image tag change on main
    Argo->>Hub: Pull l00204886/donegal-mica-api:<git-sha>
    Argo->>K8s: Rolling update across worker & worker2 (Pod Anti-Affinity)
    K8s->>K8s: Readiness Probe: GET /health/deep (Live 2004 Canary ONNX Prediction)

    loop Continuous Monitoring & Drift Retraining (Cron / Dispatch)
        Git->>Runner: Trigger 4-drift-retrain.yml
        Runner->>Runner: make drift-retrain (src/drift_monitor.py with Evidently)
        Runner->>Git: Upload artifact: evidently-mica-drift-report (drift_report.html)
        alt Data Drift Detected (drifted_columns_share >= 0.30)
            Runner->>Git: gh workflow run 2-train-register.yml (Closed-Loop Retraining)
        end
    end
```

---

## 3. Stage-by-Stage Execution & Runtime Location Matrix

| Stage | Workflow File & `Makefile` Target | Where It Runs (Execution Environment) | Core Scripts & Tooling | Key Inputs | Key Outputs & Governance Gates |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Data Acquisition, Cleaning & CI** | `.github/workflows/1-ingest-clean.yml`<br/>`make ingest-clean`<br/>`make test` | **GitHub Actions Cloud Runner** (`ubuntu-latest`) or Local Dev (`.venv`) | `src/generate_data.py`<br/>`src/clean_preprocess.py`<br/>`Pandera`, `pytest` | Synthetic Donegal timeline parameters (`seed=42`, `500` houses + injected defects) | `data/raw/mica_houses.csv` (505 rows)<br/>`data/processed/clean_mica.csv` (500 rows, **`house_id` & `latent_exposure` dropped**)<br/>Deterministic **SHA-256 dataset hash** |
| **Stage 2: Model Training, MLflow & ONNX Export** | `.github/workflows/2-train-register.yml`<br/>`make train`<br/>(`scripts/pipeline.sh train`) | **In-Cluster KinD Runner Pod** (`mlops-infra/github-actions-runner`, labels: `[self-hosted, mlops-kind]`) with automatic fallback to `ubuntu-latest` | `src/train.py`<br/>`scikit-learn`, `MLflow`, `skl2onnx`, `onnxruntime`, `matplotlib` | `data/processed/clean_mica.csv` | **Quality Gate: $R^2 \ge 0.80$** (`R² = 0.9454`, 5-Fold CV `0.9697`)<br/>`artifacts/model.onnx` (`opset=15`)<br/>`artifacts/reference_data.csv`<br/>MLflow Registry `donegal-mica-rf-onnx` (`@champion`) |
| **Stage 3: Container Build & GitOps Promotion** | `.github/workflows/3-build-deploy.yml`<br/>`make docker-build-push`<br/>`make gitops-promote` | **GitHub Actions Cloud Runner** (`ubuntu-latest`) pushing to **Docker Hub** & committing to **GitHub `main`** | `Dockerfile` (multi-stage)<br/>`scripts/pipeline.sh`<br/>`Kustomize` (`kubectl kustomize`) | `artifacts/model.onnx`<br/>`artifacts/reference_data.csv`<br/>`src/app.py` | Docker image `l00204886/donegal-mica-api:<sha>`<br/>Updated `newTag` in `k8s/overlays/kind/kustomization.yaml` committed with `[skip ci]` |
| **Stage 4: Continuous Drift Monitoring & Retraining (CT/CM)** | `.github/workflows/4-drift-retrain.yml`<br/>`make drift-retrain`<br/>(`scripts/pipeline.sh drift-retrain`) | **In-Cluster KinD Runner Pod** (`mlops-infra/github-actions-runner`) or `ubuntu-latest` on weekly Cron / manual dispatch | `src/drift_monitor.py`<br/>`Evidently` (`DataDriftPreset`)<br/>`gh workflow run` | `artifacts/reference_data.csv` vs. `data/inference_logs.csv` (or `--simulate-drift`) | `artifacts/drift_report.html`<br/>JSON drift summary (`drifted_columns_share`)<br/>Auto-triggers `2-train-register.yml` when drift $\ge 30\%$ |
| **Stage 5: GitOps Deployment & Multi-Node Serving** | `k8s/argocd-app.yaml`<br/>`k8s/overlays/kind/`<br/>`make kind-bootstrap` | **3-Node KinD Cluster (`donegal-mica-mlops`)**:<br/>- `control-plane`: NGINX Ingress<br/>- `worker` & `worker2`: Flask ONNX Pods, MLflow, ArgoCD | `ArgoCD`<br/>`NGINX Ingress`<br/>`Gunicorn` + `Flask`<br/>`onnxruntime`<br/>`prometheus_client` | Model-Baked container image from Docker Hub / KinD image store | Live services on port `8080`:<br/>- `mica.localtest.me:8080` (`/`, `/predict`, `/health`, **`/health/deep` canary**, `/metrics`)<br/>- `mlflow.localtest.me:8080`<br/>- `argocd.localtest.me:8080` |
