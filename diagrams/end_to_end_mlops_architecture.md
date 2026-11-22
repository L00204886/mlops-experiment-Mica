# Donegal Mica MLOps Platform Architecture — Visual Guide & Runtime Locations

This document presents the high-level architecture diagram for the **Donegal Mica Structural Risk MLOps Platform**, showing both the **machine learning component flow** and **exact execution boundaries** (**Zone 1: GitHub Actions Cloud & Docker Hub** vs. **Zone 2: Local 3-Node KinD Kubernetes Cluster**).

![Donegal Mica MLOps Platform Architecture](end_to_end_mlops_architecture.svg)

---

## 1. Where Everything Runs (Presentation Cheat-Sheet)

| Component / Stage | Where It Runs (Execution Location) | Role in the Pipeline |
| :--- | :--- | :--- |
| **Raw Data (`mica_houses.csv`) & Pandera Validation** | **Zone 1: GitHub Actions Cloud (`ubuntu-latest`)** *(Workflow 1: `1-ingest-clean.yml` via `make ingest-clean`)* | Generates 505 Donegal housing records, cleans dirty data defects, **drops `house_id` & `latent_exposure`** (target leakage removal), and validates the Pandera schema. |
| **CSV Data Store (`clean_mica.csv` & `reference_data.csv`)** | **Zone 1: GitHub Artifacts & Repository** *(Baked into container & mounted in KinD runner)* | Stores the 500 validated training rows (`SHA-256` hashed) and the 400-row `X_train` baseline distribution for drift detection. |
| **Training Pipeline (`src/train.py`)** | **Zone 2: KinD Cluster (`mlops-infra` Self-Hosted Runner Pod)** *(Workflow 2: `2-train-register.yml` via `make train`, with Cloud fallback)* | Trains `RandomForestRegressor` (80/20 split + 5-Fold CV), enforces the **`R² >= 0.80` quality gate** (`R² = 0.9454`), and compiles `artifacts/model.onnx`. |
| **MLflow Server (`mlflow-tracking:5000`)** | **Zone 2: KinD Cluster (`namespace: mlops-infra`)** *(Exposed at `http://mlflow.localtest.me:8080`)* | Standalone MLflow v2 server (`--serve-artifacts` on a Kubernetes PVC) storing experiment parameters, metrics, lineage tags, and the `@champion` registered model. |
| **Docker Hub & Kustomize GitOps** | **Zone 1: GitHub Actions Cloud & Docker Hub** *(Workflow 3: `3-build-deploy.yml` via `make docker-build-push` & `make gitops-promote`)* | Bakes `model.onnx` + `reference_data.csv` into `l00204886/donegal-mica-api:<git-sha>`, pushes to Docker Hub, and updates `newTag` in `k8s/overlays/kind/kustomization.yaml` (`[skip ci]`). |
| **ArgoCD GitOps Controller** | **Zone 2: KinD Cluster (`namespace: argocd`)** *(Exposed at `http://argocd.localtest.me:8080`)* | Watches `k8s/overlays/kind` on the `main` branch and automatically reconciles the KinD cluster (`prune: true`, `selfHeal: true`). |
| **Client UI & NGINX Ingress Controller** | **Zone 2: KinD Cluster (`control-plane` node, `namespace: ingress-nginx`)** *(Listening on `localhost:8080` / `mica.localtest.me:8080`)* | Routes external browser and API traffic to the Flask ONNX service, MLflow UI, and ArgoCD UI. |
| **Flask + ONNX Prediction API (`src/app.py`)** | **Zone 2: KinD Cluster (`worker` & `worker2` nodes, `namespace: default`)** *(2 Pod Replicas with Pod Anti-Affinity)* | Serves the Tailwind Donegal presets UI (`GET /`), ONNX inference (`POST /predict`), liveness (`GET /health`), **live 2004 canary readiness probe (`GET /health/deep`)**, and Prometheus metrics (`GET /metrics`). |
| **Evidently AI Drift Monitor (`src/drift_monitor.py`)** | **Zone 2: KinD Cluster (`mlops-infra` Self-Hosted Runner Pod)** *(Workflow 4: `4-drift-retrain.yml` via `make drift-retrain`)* | Compares `reference_data.csv` against live/simulated prediction logs (`data/inference_logs.csv`), publishes `drift_report.html`, and triggers **Workflow 2 (`Retrain Trigger`)** when drift $\ge 30\%$. |

---

## 2. Companion Mermaid Diagram (Execution Zones)

```mermaid
flowchart LR
    subgraph Z1["Zone 1: GitHub Actions Cloud (ubuntu-latest) & Docker Hub"]
        RAW["Raw Data<br/>(mica_houses.csv)"] --> PANDERA["Pandera Validation<br/>(Drops Leakage & Defects)"]
        PANDERA --> CSV["CSV Data Store<br/>(clean_mica.csv & reference.csv)"]
        DHUB["Docker Hub Registry<br/>(Model-Baked ONNX Image)"] --> KUST["Kustomize GitOps<br/>(k8s/overlays/kind [skip ci])"]
    end

    subgraph Z2["Zone 2: Local 3-Node KinD Kubernetes Cluster (donegal-mica-mlops)"]
        TRAIN["Training Pipeline<br/>(KinD Runner Pod • R² >= 0.80)"] --> MLFLOW["MLflow v2 Server<br/>(Tracking & @champion Registry)"]
        ARGO["ArgoCD GitOps<br/>(argocd Namespace)"] --> FLASK["Flask + ONNX API<br/>(2 Pods on Worker Nodes 1 & 2)"]
        CLIENT["Client UI & NGINX Ingress<br/>(Control-Plane :8080)"] <--> FLASK
        FLASK -.->|"inference_logs.csv"| EVID["Evidently AI Monitoring<br/>(KinD Runner Pod • Drift >= 30%)"]
        EVID ==>|"ALERT: Retrain Trigger"| TRAIN
    end

    CSV -->|"clean_mica.csv"| TRAIN
    MLFLOW -->|"Exports model.onnx"| DHUB
    KUST -->|"GitOps Watch"| ARGO
```
