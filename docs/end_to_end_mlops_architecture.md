# Donegal Mica MLOps Platform Architecture — Visual Guide & Runtime Locations

This document presents the end-to-end architecture diagram for the **Donegal Mica Structural Risk MLOps Platform**, highlighting:
1. **Portable `.env` Configuration (`make configure` & `make github-secrets`)** driving GitHub, Docker Hub, Kustomize, KinD, and MLflow settings.
2. **Modular Single-Responsibility Codebase:** Dedicated `src/{common,data,training,inference,monitoring}/` packages, `docker/Dockerfile`, and split `requirements/{serving,pipeline}.txt`.
3. **Execution Boundaries:** **Zone 1 (GitHub Actions Cloud & Docker Hub)** vs. **Zone 2 (Local 3-Node KinD Kubernetes Cluster over `mkcert` HTTPS `:443`)**.
4. **Gated Pre-Production Validation & MLflow Registry Promotion:** Candidate models are registered in stock MLflow v2 as **`@testing`** (tagged with `semver`, `release`, and `image`), deployed first to the isolated **`testing` Kubernetes namespace** (`k8s/overlays/testing`), validated by **`src/training/validate_gate.py` (5 Checks)**, promoted in MLflow to **`@production`**, and only then promoted with the exact validated image tag to the **`production` Kubernetes namespace** (`k8s/overlays/production`).

![Donegal Mica MLOps Platform Architecture](end_to_end_mlops_architecture.svg)

---

## 1. Where Everything Runs (Presentation Cheat-Sheet)

| Component / Stage | Where It Runs (Execution Location) | Role in the Pipeline |
| :--- | :--- | :--- |
| **`.env` & `scripts/{common,configure_env}.sh`** | **Local Dev & GitHub Actions Secrets/Variables** *(`make env-init`, `make configure`, `make github-secrets`)* | Centralizes `GITHUB_USER`, `REPO_NAME`, `DOCKERHUB_USERNAME`, `IMAGE_NAME`, `CLUSTER_NAME`, `TESTING_NAMESPACE`, `PRODUCTION_NAMESPACE`, `*.localtest.me` HTTPS hosts, and MLOps thresholds in one portable file. |
| **Raw Data & Pandera Cleaning (`src/data/{generate,clean}.py`)** | **Zone 1: GitHub Actions Cloud (`ubuntu-latest`)** *(Workflow 1: `1-ingest-clean.yml` via `make ingest-clean` & `make test`)* | Generates Donegal housing records (`DATA_ROWS=500` + injected defects), deduplicates/imputes dirty values, **drops `house_id` & `latent_exposure`** (leakage removal), validates the Pandera schema, and runs the 4-stage `pytest` suite. |
| **CSV Data Store (`clean_mica.csv` & `reference_data.csv`)** | **Zone 1: GitHub Artifacts & Repository** *(Baked into container & mounted in KinD runner)* | Stores the 500 validated training rows (`SHA-256` hashed) and the 400-row `X_train` baseline distribution for drift detection. |
| **Training Pipeline (`src/training/train.py`)** | **Zone 2: KinD Cluster (`mlops-infra` Self-Hosted Runner Pod)** *(Workflow 2: `2-train-register.yml` via `make train`, with Cloud fallback)* | Trains `RandomForestRegressor` (80/20 split + 5-Fold CV), enforces the **`R² >= 0.80` quality gate** (`R² = 0.9454`), compiles `artifacts/model.onnx`, and registers the version in MLflow as **`@testing`** with SemVer tags (`semver`, `release`, `image`). |
| **Stock MLflow v2 Server (`mlflow-tracking:5000`)** | **Zone 2: KinD Cluster (`namespace: mlops-infra`)** *(Exposed at `https://mlflow.localtest.me`)* | Stock MLflow v2 server (`--serve-artifacts` on a Kubernetes PVC) storing experiment runs, dataset lineage, diagnostic plots, and managing the **`@testing` → `@production`** model registry transition. |
| **Slim Serving Image (`docker/Dockerfile`) & Dual Overlays** | **Zone 1: GitHub Actions Cloud & Docker Hub** *(Workflow 3: `3-build-deploy.yml` via `make docker-build-push`)* | Installs only the 5 runtime packages in `requirements/serving.txt`, bakes `model.onnx` + `reference_data.csv`, pushes `v1.2.<N>-g<sha7>`, `v1.2.<N>`, and `latest` to Docker Hub, and stages updates across `k8s/overlays/testing` and `k8s/overlays/production`. |
| **ArgoCD GitOps Controller** | **Zone 2: KinD Cluster (`namespace: argocd`)** *(Exposed at `https://argocd.localtest.me`)* | Manages two GitOps applications (`donegal-mica-testing` watching `k8s/overlays/testing` and `donegal-mica-production` watching `k8s/overlays/production`) with automated sync, pruning, and self-healing. |
| **Testing Namespace Gate (`src/training/validate_gate.py`)** | **Zone 2: KinD Cluster (`namespace: testing`, 1 Pod)** *(Exposed at `https://mica-test.localtest.me`, validated via `make validate-testing`)* | Runs the **5-Check Pre-Production Validation Suite** (`/health` + `/health/deep` canary, 4 Donegal Golden Scenarios & tier ordering, HTTP 400 negative contract check, Prometheus `/metrics`, and ONNX SHA-256 provenance alignment), logs validation metrics to MLflow, and **promotes `@testing` → `@production`**. |
| **Production Serving (`src/inference/{app,api,ui}.py`)** | **Zone 2: KinD Cluster (`namespace: production`, 2 Pods on `worker` & `worker2`)** *(Exposed at `https://mica-prod.localtest.me` via `make promote-production`)* | Unlocked **only after Testing Namespace validation passes**. Runs 2 anti-affinity Gunicorn + ONNX Runtime replicas serving the Predictor UI (`GET /`), REST API (`POST /predict`), `/health/deep` canary checks, and Prometheus `/metrics`. |
| **Client UI & NGINX HTTPS Ingress (`:443`)** | **Zone 2: KinD Cluster (`control-plane` node, `namespace: ingress-nginx`)** *(Listening on standard HTTPS `:443` & HTTP `:80`)* | Terminates trusted `mkcert` SAN TLS (`secret/localtest-tls`) on the control-plane node and routes traffic across `mica-test`, `mica-prod`, `mlflow`, `argocd`, `grafana`, and `prometheus.localtest.me`. |
| **Observability, Drift CLI & Simulator (`src/monitoring/*`)** | **Zone 2: KinD Cluster (`production` + `mlops-infra`)** *(Workflow 4: `4-drift-retrain.yml` & `/monitor` UI)* | `metrics.py` exports KS drift gauges to Prometheus/Grafana (`https://grafana.localtest.me`), `simulator.py` drives the interactive `/monitor` auto-retrain simulator, and `drift_cli.py` runs scheduled Evidently checks (`drift_report.html`) dispatching **Workflow 2** when drift $\ge 30\%$. |

---

## 2. Companion Mermaid Diagram (Execution Zones & Gated `@testing` → `@production` Promotion)

```mermaid
flowchart LR
    subgraph Z1["Zone 1: GitHub Actions Cloud (ubuntu-latest), .env Config & Docker Hub"]
        ENV[".env Config<br/>(make configure)"] --> RAW["Raw Data<br/>(src/data/generate.py)"]
        RAW --> PANDERA["Pandera Validation<br/>(src/data/clean.py)"]
        PANDERA --> CSV["CSV Data Store<br/>(clean_mica.csv & reference.csv)"]
        DHUB["Docker Hub Registry<br/>(docker/Dockerfile • v1.2.N-gSHA)"] --> KUST["Dual Kustomize Overlays<br/>(1. overlays/testing -> 2. overlays/production)"]
    end

    subgraph Z2["Zone 2: Local 3-Node KinD Kubernetes Cluster (HTTPS :443)"]
        TRAIN["Training Pipeline (WF2)<br/>(src/training/train.py • R² >= 0.80)"] -->|"Registers @testing"| MLFLOW["Stock MLflow v2 Server<br/>(@testing -> @production Registry)"]
        ARGO["ArgoCD GitOps<br/>(https://argocd.localtest.me)"] --> TEST_NS["Testing Namespace (1 Pod)<br/>(https://mica-test.localtest.me<br/>5-Check Gate)"]
        TEST_NS -->|"Promotes @testing -> @production"| MLFLOW
        TEST_NS ==>|"PASS: Unlocks Production"| PROD_NS["Production Namespace (2 Pods)<br/>(Workers 1 & 2 • https://mica-prod.localtest.me)"]
        CLIENT["Client UI & NGINX Ingress<br/>(Control-Plane HTTPS :443)"] <--> PROD_NS
        PROD_NS -.->|"inference_logs.csv & /metrics"| EVID["Evidently & Simulator (WF4)<br/>(drift_cli.py & /monitor • Drift >= 30%)"]
        EVID ==>|"ALERT: Retrain Trigger"| TRAIN
    end

    CSV -->|"clean_mica.csv"| TRAIN
    MLFLOW -->|"Exports model.onnx"| DHUB
    KUST -->|"GitOps Sync"| ARGO
```
