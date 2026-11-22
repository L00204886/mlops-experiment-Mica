# High-Level Technical Design: Donegal Mica Risk MLOps Platform

## 1. Architectural Overview
The platform implements a decoupled, reproducible MLOps pipeline for predicting Donegal housing mica remediation risk (`mica_risk_score`, scale `0` to `10`) using CSV-backed data stages, MLflow lineage tracking, a **model-baked ONNX Flask container**, GitHub Actions CI/CD and continuous retraining (orchestrated via a unified `Makefile` and `scripts/pipeline.sh`), and declarative **Kustomize** GitOps deployment via **ArgoCD** onto a local **3-Node KinD** cluster.

### 1.1 End-to-End System & 3-Node KinD Architecture Blueprint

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
        GEN["src/generate_data.py<br/>500 Houses + Injected Defects"]:::stage1 --> RAW[("data/raw/mica_houses.csv<br/>505 Raw Rows")]:::artifact
        RAW --> CLEAN["src/clean_preprocess.py<br/>Dedupe, Median Impute,<br/>DROP house_id & latent_exposure,<br/>Pandera Schema Check"]:::stage1
        CLEAN --> PROC[("data/processed/clean_mica.csv<br/>500 Rows + SHA-256 Hash")]:::artifact
    end

    subgraph S2["2. Training, MLflow v2 & Model-Baked Image (make train / docker-build-push)"]
        TRAIN["src/train.py (Hybrid In-Cluster Runner)<br/>RandomForestRegressor (80/20 + 5-Fold CV)"]:::stage2 --> GATE{"Quality Gate<br/>Holdout R² >= 0.80?<br/>(Actual: 0.9454)"}:::gate
        GATE -->|"Pass"| MLFLOW[("Standalone MLflow v2 (PVC)<br/>mlflow.localtest.me:8080")]:::artifact
        GATE -->|"Pass"| ONNX[("artifacts/model.onnx<br/>+ artifacts/reference_data.csv")]:::artifact
        ONNX --> DOCKER["Multi-Stage Dockerfile<br/>Bakes model.onnx + reference_data.csv<br/>l00204886/donegal-mica-api:&lt;git-sha&gt;"]:::stage2
    end

    subgraph S3["3. Kustomize GitOps & 3-Node KinD Cluster (make gitops-promote / kind-bootstrap)"]
        KUST["scripts/pipeline.sh gitops-promote<br/>Updates Kustomize newTag in<br/>k8s/overlays/kind/kustomization.yaml<br/>Commits [skip ci] to main"]:::stage3 --> ARGO["ArgoCD Controller<br/>argocd.localtest.me:8080<br/>Auto-Sync & Self-Heal"]:::stage3
        ARGO --> KIND["3-Node KinD: donegal-mica-mlops<br/>NGINX Ingress + 2x Anti-Affinity Pods"]:::stage3
    end

    subgraph S4["4. Canary Probes, Telemetry & CT Loop (make drift-retrain)"]
        API["Flask + ONNX Service (src/app.py)<br/>GET /, POST /predict, GET /health,<br/>GET /health/deep (Canary Probe)"]:::stage4 --> LOGS[("data/inference_logs.csv<br/>+ Prometheus GET /metrics")]:::artifact
        LOGS --> DRIFT["src/drift_monitor.py (Evidently AI)<br/>DataDriftPreset (Threshold >= 30%)<br/>drift_report.html"]:::gate
    end

    PROC --> TRAIN
    DOCKER --> KUST
    KIND --> API
    ONNX -.-> DRIFT
    DRIFT ==>|"gh workflow run 2-train-register.yml"| TRAIN
```

### 1.2 GitHub Actions CI/CD/CT Workflow Topology & Branching Flow

![GitHub Actions CI/CD/CT & Branching Flow](diagrams/cicd_gitops_flow.svg)

---

## 2. Data & Feature Design
* **Raw Dataset (`data/raw/mica_houses.csv`):** 500 synthetic records reflecting the Donegal timeline (`year_built` `1970` to `2024`: low risk pre-1985, rising through the 1990s, peaking around 2004, tailing off post-2020), `supplier_risk` (`0` to `1`), `distance_to_risk_zone_km` (`0` to `80`), `rainfall_index` (`0` to `1`), `distance_to_coast_km` (`0` to `50`), `latent_exposure` (`0` to `1`), `crack_severity` (`0` to `10`), and target `mica_risk_score` (`0` to `10`). Intentional data quality defects (missing `rainfall_index`, out-of-range `crack_severity`, and duplicate `house_id` rows) are injected so preprocessing has real anomalies to resolve.
* **Preprocessing & Leakage Prevention:** Deduplicates by `house_id`, repairs out-of-bounds `crack_severity`, applies median imputation, and **drops `house_id` and `latent_exposure`** prior to training because `latent_exposure` represents an unobservable real-world root-cause stand-in rather than an available inference feature.
* **Contract Enforcement & Lineage:** A **Pandera** `DataFrameSchema` enforces column types and value bounds before writing `data/processed/clean_mica.csv`. A deterministic SHA-256 dataset hash and row counts are recorded as MLflow run tags to preserve data lineage.

---

## 3. Model Lifecycle & Serving Architecture
* **Training & Lineage (`MLflow`):** Trains a regression model (such as `RandomForestRegressor`) on an 80/20 train/test split, logs hyperparameters, `RMSE`, `MAE`, and `R2`, enforces a minimum quality gate (`R2 >= 0.80`), and records lineage tags and artifacts (with optional MinIO/S3 object storage support).
* **Model-Baked Container (`ONNX` + `Flask`):** The trained model is exported to `artifacts/model.onnx` and baked directly into the Flask Docker image pushed to **Docker Hub**. Baking the ONNX artifact avoids runtime artifact-fetch failures inside local KinD pods and provides fast, deterministic CPU inference via `onnxruntime`.
* **API & UI Surface (`Flask`):**
  * `GET /`: Serves a responsive web UI with preset Donegal house scenarios (such as a 2004 high-risk home, a 1978 pre-mica baseline, and a 2023 post-regulation build), interactive feature inputs/sliders, a risk score/tier readout, and a deep-health trigger.
  * `POST /predict`: Validates input features, runs ONNX inference, returns `mica_risk_score`, `risk_tier` (`LOW`, `MODERATE`, or `HIGH`), and `remediation_priority`, logs predictions to CSV, and updates Prometheus metrics.
  * `GET /health` & `GET /health/deep`: `/health` provides a lightweight liveness response, while `/health/deep` verifies ONNX model/session readiness and executes a **live synthetic canary prediction**, checking for a valid finite score in `[0.0, 10.0]` before returning `200 OK` (or `503 Service Unavailable` on failure).
  * `GET /metrics`: Exposes Prometheus counters, latency histograms, health failure counters, and rolling feature gauges.

---

## 4. CI/CD, GitOps & Continuous Training/Monitoring
* **GitHub Actions Workflows:**
  1. **Ingestion & Cleaning (`1-ingest-clean.yml`):** Generates and cleans CSV data, runs Pandera validation and `pytest`, and publishes `data/processed/clean_mica.csv`.
  2. **Training & Registration (`2-train-register.yml`):** Trains the model, enforces the `R2` quality gate, logs MLflow lineage/metrics, and exports `artifacts/model.onnx` and `artifacts/reference_data.csv`.
  3. **Build & GitOps Promotion (`3-build-deploy.yml`):** Builds and pushes the container image to Docker Hub (`<git-sha>` and `latest`), updates the image tag in `k8s/base/deployment.yaml`, and commits back to `main` with `[skip ci]`.
  4. **Drift & Retraining (`4-drift-retrain.yml`):** Uses **Evidently** to compare incoming or simulated feature distributions against `artifacts/reference_data.csv`, generates a drift report, and triggers `2-train-register.yml` when drift exceeds threshold.
* **KinD & ArgoCD Deployment:** **ArgoCD** watches the Git repository and reconciles Kubernetes manifests (`Deployment`, `Service`, `ServiceMonitor`, and optional MinIO/MLflow manifests) in the local **KinD** cluster with automated sync and self-healing enabled, paired with Prometheus/Grafana monitoring.