# Donegal Mica MLOps Platform Architecture — Visual Guide & Runtime Locations

This document presents the high-level architecture diagram for the **Donegal Mica Structural Risk MLOps Platform**, showing:
1. **Portable `.env` Configuration (`make configure` & `make github-secrets`)** driving GitHub, Docker Hub, Kustomize, KinD, and MLflow settings.
2. **Exact Execution Boundaries:** **Zone 1 (GitHub Actions Cloud & Docker Hub)** vs. **Zone 2 (Local 3-Node KinD Kubernetes Cluster)**.
3. **Gated Pre-Production Validation & MLflow Registry Promotion:** Candidate models are registered in MLflow as **`@candidate`**, deployed first to the isolated **`testing` Kubernetes namespace** (`k8s/overlays/testing`), validated by **`src/validate_testing_env.py` (4 Gates)**, promoted in MLflow to **`@production` / `@champion`**, and only then promoted to the **`production` Kubernetes namespace** (`k8s/overlays/production`).

![Donegal Mica MLOps Platform Architecture](end_to_end_mlops_architecture.svg)

---

## 1. Where Everything Runs (Presentation Cheat-Sheet)

| Component / Stage | Where It Runs (Execution Location) | Role in the Pipeline |
| :--- | :--- | :--- |
| **`.env` & `scripts/configure_env.sh`** | **Local Dev & GitHub Actions Secrets/Variables** *(`make env-init`, `make configure`, `make github-secrets`)* | Centralizes `GITHUB_USER`, `REPO_NAME`, `DOCKERHUB_USERNAME`, `IMAGE_NAME`, `CLUSTER_NAME`, `TESTING_NAMESPACE`, `PRODUCTION_NAMESPACE`, and MLOps thresholds in one portable file. |
| **Raw Data (`mica_houses.csv`) & Pandera Validation** | **Zone 1: GitHub Actions Cloud (`ubuntu-latest`)** *(Workflow 1: `1-ingest-clean.yml` via `make ingest-clean`)* | Generates 505 Donegal housing records, cleans dirty data defects, **drops `house_id` & `latent_exposure`** (target leakage removal), and validates the Pandera schema. |
| **CSV Data Store (`clean_mica.csv` & `reference_data.csv`)** | **Zone 1: GitHub Artifacts & Repository** *(Baked into container & mounted in KinD runner)* | Stores the 500 validated training rows (`SHA-256` hashed) and the 400-row `X_train` baseline distribution for drift detection. |
| **Training Pipeline (`src/train.py`)** | **Zone 2: KinD Cluster (`mlops-infra` Self-Hosted Runner Pod)** *(Workflow 2: `2-train-register.yml` via `make train`, with Cloud fallback)* | Trains `RandomForestRegressor` (80/20 split + 5-Fold CV), enforces the **`R² >= 0.80` quality gate** (`R² = 0.9454`), compiles `artifacts/model.onnx`, and registers the version in MLflow as **`@candidate`** (`artifacts/model_metadata.json`). |
| **MLflow v2 Server (`mlflow-tracking:5000`)** | **Zone 2: KinD Cluster (`namespace: mlops-infra`)** *(Exposed at `https://mlflow.localtest.me`)* | Standalone MLflow v2 server (`--serve-artifacts` on a Kubernetes PVC) storing experiment runs, dataset lineage, diagnostic plots, and managing the **`@candidate` → `@production` / `@champion`** model registry promotion. |
| **Docker Hub & Dual Kustomize Overlays** | **Zone 1: GitHub Actions Cloud & Docker Hub** *(Workflow 3: `3-build-deploy.yml` via `make docker-build-push`)* | Bakes `model.onnx` + `reference_data.csv` into `l00204886/donegal-mica-api:<git-sha>`, pushes to Docker Hub, and stages updates across `k8s/overlays/testing` and `k8s/overlays/production`. |
| **ArgoCD GitOps Controller** | **Zone 2: KinD Cluster (`namespace: argocd`)** *(Exposed at `https://argocd.localtest.me`)* | Manages two GitOps applications (`donegal-mica-testing` watching `k8s/overlays/testing` and `donegal-mica-production` watching `k8s/overlays/production`) with automated sync and self-healing. |
| **Testing Namespace Gate (`src/validate_testing_env.py`)** | **Zone 2: KinD Cluster (`namespace: testing`, 1 Pod)** *(Exposed at `https://mica-test.localtest.me`, validated via `make validate-testing`)* | Runs the **4-Gate Pre-Production Validation Suite** (`/health/deep` canary, 4 Donegal Golden Scenarios & tier ordering, HTTP 400 negative contract check, Prometheus `/metrics`), logs validation metrics to MLflow, and **promotes `@candidate` → `@production`**! |
| **Production Namespace (`src/app.py`)** | **Zone 2: KinD Cluster (`namespace: production`, 2 Pods on `worker` & `worker2`)** *(Exposed at `https://mica-prod.localtest.me` via `make promote-production`)* | Unlocked **only after Testing Namespace validation passes**. Runs 2 anti-affinity Gunicorn + ONNX Runtime replicas serving live predictions (`POST /predict`), `/health/deep` canary checks, and `/metrics`. |
| **Client UI & NGINX Ingress Controller** | **Zone 2: KinD Cluster (`control-plane` node, `namespace: ingress-nginx`)** *(Listening on standard HTTPS `:443` & HTTP `:80`)* | Terminates trusted `*.localtest.me` TLS (`localtest-tls`) and routes traffic across `https://mica-test.localtest.me` (`testing`), `https://mica-prod.localtest.me` (`production`), `https://mlflow.localtest.me` (`mlops-infra`), and `https://argocd.localtest.me` (`argocd`). |
| **Evidently AI Drift Monitor (`src/drift_monitor.py`)** | **Zone 2: KinD Cluster (`mlops-infra` Self-Hosted Runner Pod)** *(Workflow 4: `4-drift-retrain.yml` via `make drift-retrain`)* | Compares `reference_data.csv` against live/simulated prediction logs (`data/inference_logs.csv`), publishes `drift_report.html`, and triggers **Workflow 2 (`Retrain Trigger`)** when drift $\ge 30\%$. |

---

## 2. Companion Mermaid Diagram (Execution Zones & Gated Testing → Production Promotion)

```mermaid
flowchart LR
    subgraph Z1["Zone 1: GitHub Actions Cloud (ubuntu-latest), .env Config & Docker Hub"]
        ENV[".env Config<br/>(make configure)"] --> RAW["Raw Data<br/>(mica_houses.csv)"]
        RAW --> PANDERA["Pandera Validation<br/>(Drops Leakage & Defects)"]
        PANDERA --> CSV["CSV Data Store<br/>(clean_mica.csv & reference.csv)"]
        DHUB["Docker Hub Registry<br/>(Model-Baked ONNX Image)"] --> KUST["Dual Kustomize Overlays<br/>(1. overlays/testing -> 2. overlays/production)"]
    end

    subgraph Z2["Zone 2: Local 3-Node KinD Kubernetes Cluster (donegal-mica-mlops)"]
        TRAIN["Training Pipeline (WF2)<br/>(KinD Runner Pod • R² >= 0.80)"] -->|"Registers @candidate"| MLFLOW["MLflow v2 Server<br/>(@candidate -> @production Registry)"]
        ARGO["ArgoCD GitOps<br/>(Testing & Production Apps)"] --> TEST_NS["Testing Namespace (1 Pod)<br/>(mica-test.localtest.me:8080<br/>4-Gate Validator)"]
        TEST_NS -->|"Promotes @candidate -> @production"| MLFLOW
        TEST_NS ==>|"PASS: Unlocks Production"| PROD_NS["Production Namespace (2 Pods)<br/>(Workers 1 & 2 • mica.localtest.me:8080)"]
        CLIENT["Client UI & NGINX Ingress<br/>(Control-Plane :8080)"] <--> PROD_NS
        PROD_NS -.->|"inference_logs.csv"| EVID["Evidently AI Monitoring (WF4)<br/>(KinD Runner Pod • Drift >= 30%)"]
        EVID ==>|"ALERT: Retrain Trigger"| TRAIN
    end

    CSV -->|"clean_mica.csv"| TRAIN
    MLFLOW -->|"Exports model.onnx"| DHUB
    KUST -->|"GitOps Sync"| ARGO
```
