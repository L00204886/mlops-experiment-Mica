# MLOps Assessment Report: Donegal Mica Structural Risk Platform

**Student:** Eamon Foy | **Module:** Big Data Architecture & MLOps | **Assessment:** End-to-End MLOps Pipeline Specification (2 Pages)

---

## 1. Introduction & Details of Use Case

Defective concrete blocks containing excessive free muscovite mica have caused widespread structural degradation across residential properties in County Donegal, Ireland. Engineers assessing properties under the *I.S. 465:2018* protocol evaluate a combination of construction era, quarry supply-chain exposure, environmental freeze-thaw weathering, and visible cracking to determine remediation urgency.

This project designs and implements an automated, production-grade **Donegal Mica Structural Risk Prediction Platform** that predicts a continuous `mica_risk_score` (`0.0` to `10.0`) and classifies properties into actionable remediation tiers (`LOW` `< 4.0`, `MODERATE` `4.0–6.99`, and `HIGH` `>= 7.0` with `remediation_priority = True`).

### Dataset Design, Quality Defects & Target Leakage Prevention
To avoid external database overhead while exercising realistic data engineering controls, the platform uses deterministic CSV storage across all stages:
- **Raw Data Generation (`src/generate_data.py` → `data/raw/mica_houses.csv`):** Synthesizes 500 Donegal housing records reflecting the historical construction risk curve (`year_built` `1970–2024`: low risk pre-1985, rising through the 1990s boom, peaking around 2004, and dropping post-2020 following stricter aggregate regulations), alongside `supplier_risk` (`0–1`), `distance_to_risk_zone_km` (`0–80`), `rainfall_index` (`0–1`), `distance_to_coast_km` (`0–50`), `latent_exposure` (`0–1`), `crack_severity` (`0–10`), and target `mica_risk_score` (`0–10`). To test pipeline resilience, the generator intentionally injects **15 missing (`NaN`) `rainfall_index` values**, **10 invalid (`-1.0`) `crack_severity` sensor anomalies**, and **5 duplicate `house_id` records** (505 raw rows total).
- **Preprocessing, Imputation & Leakage Removal (`src/clean_preprocess.py` → `data/processed/clean_mica.csv`):** Deduplicates records by `house_id`, masks out-of-range `crack_severity` values (`< 0` or `> 10`) to `NaN`, and imputes missing values using robust column medians. Critically, **`house_id` and `latent_exposure` are dropped prior to training**. Because `latent_exposure` represents unobservable laboratory core-sample mica percentage that is unknown at initial visual survey time, retaining it would cause severe **target leakage**. A strict **Pandera** `DataFrameSchema` validates the types and numerical bounds of all 7 remaining columns before writing `clean_mica.csv` and emitting a deterministic **SHA-256 dataset lineage hash**.

---

## 2. MLOps Strategy Employed (Stages, Tooling & Model-Baked vs. Fetched Design)

While the assessment specification requires at least 4 pipeline stages, this platform implements **all 6 MLOps stages**:
1. **Data Acquisition & Preprocessing:** Automated defect cleaning, leakage removal, Pandera contract validation, and SHA-256 hashing.
2. **Model Training & Testing:** An 80/20 train/test split (`random_state=42`) trains a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`) in `src/train.py`, evaluating `RMSE`, `MAE`, and `R2` and enforcing an automated **quality gate (`R2 >= 0.80`)** alongside a comprehensive `pytest` suite (`tests/test_pipeline.py`).
3. **Model Deployment:** Multi-stage Docker packaging (`Dockerfile`) serving a Gunicorn + Flask microservice (`src/app.py`) deployed via **Kustomize** overlays (`k8s/base` and `k8s/overlays/kind`) onto a **3-node local KinD (Kubernetes in Docker) cluster** (`1 control-plane` running the **NGINX Ingress Controller** + `2 dedicated worker nodes` running the `donegal-mica-api` serving replicas via `nodeSelector` and `podAntiAffinity`, exposed through an `Ingress` → `ClusterIP` service topology) reconciled by **ArgoCD**.
4. **Continuous Integration (CI):** Unified `Makefile` and modular shell orchestration (`scripts/`) executed identically on local developer machines and GitHub Actions runners on every push and Pull Request.
5. **Continuous Delivery (CD):** Automated Docker Hub image publication (`l00204886/donegal-mica-api:<git-sha>`) and Kustomize GitOps manifest promotion (`k8s/overlays/kind/kustomization.yaml`).
6. **Continuous Training & Monitoring (CT/CM):** Live CSV inference logging (`data/inference_logs.csv`), **Prometheus** telemetry (`/metrics`), **canary deep health probes** (`/health/deep`), and **Evidently** statistical drift detection (`src/drift_monitor.py`) that triggers automated retraining.

### Architectural Decision: Model-Baked ONNX Container vs. Model-Fetched Pattern
A central MLOps design decision is whether the serving container should **fetch** the model artifact dynamically at startup from a remote registry (e.g., MLflow/MinIO S3) or **bake** the validated model artifact directly into the immutable container image during CI/CD:

| Dimension | Model-Baked ONNX Pattern (Chosen Strategy) | Model-Fetched Pattern (Runtime S3/MLflow Pull) |
| :--- | :--- | :--- |
| **Pod Startup & Resilience** | **Zero external runtime dependencies.** Pods start in milliseconds and never fail due to MinIO/S3 network timeouts inside local KinD clusters. | Vulnerable to cold-start failures if the artifact store or credentials are unreachable during pod scaling. |
| **Inference Runtime** | **ONNX Runtime (`model.onnx`)** provides a lightweight, deterministic C++ CPU execution graph without shipping heavy training libraries (`scikit-learn`, `mlflow`) in the runtime stage. | Typically requires bundling exact matching `scikit-learn`/`pickle` dependencies in the serving container. |
| **Rollbacks & GitOps Audit** | **1:1 immutable coupling** between Git commit SHA, Docker image tag, code version, and baked ONNX model. Rolling back the image tag in Git rolls back code and model atomically. | Code version and fetched model version can desynchronize unless pinned strictly via environment configuration. |

We therefore adopt a **Hybrid Lineage + Model-Baked ONNX Strategy**: **MLflow** tracks every experiment run (hyperparameters, `RMSE`, `MAE`, `R2`, Git SHA, and dataset SHA-256 hash), while `skl2onnx` compiles the passing model into `artifacts/model.onnx` and bakes it alongside `artifacts/reference_data.csv` directly into the runtime Docker container.

---

## 3. Branching Strategy (GitHub Flow with GitOps Trunk Promotion)

The repository enforces a lightweight, disciplined **GitHub Flow + GitOps Promotion** branching strategy tailored for continuous ML delivery:
- **`feature/*` Branches:** Used for all new feature engineering, hyperparameter adjustments, or API changes. Pushing to `feature/**` or opening a Pull Request to `main` triggers **Workflow 1 (`1-ingest-clean.yml`)**, running data generation, Pandera contract validation, and the full `pytest` suite (`tests/test_pipeline.py`). Merges to `main` are blocked unless all checks pass.
- **`main` Branch (Production Trunk & GitOps Source of Truth):** Merging a PR into `main` triggers the end-to-end production pipeline (**Workflow 1 → Workflow 2 → Workflow 3**). Once the container image `l00204886/donegal-mica-api:${GITHUB_SHA}` is built and pushed to Docker Hub, Workflow 3 updates the image tag in `k8s/base/deployment.yaml` and commits back to `main` using a `[skip ci]` commit trailer to prevent recursive CI loops while notifying **ArgoCD** to sync the KinD cluster.

---

## 4. Detailed Workflows for CI/CD and CT/CM

The pipeline is decomposed into **four modular GitHub Actions workflows** in `.github/workflows/` (full visual execution-boundary diagrams are available in [`diagrams/end_to_end_mlops_architecture.md`](../diagrams/end_to_end_mlops_architecture.md), [`diagrams/end_to_end_mlops_architecture.svg`](../diagrams/end_to_end_mlops_architecture.svg), and [`diagrams/cicd_gitops_flow.svg`](../diagrams/cicd_gitops_flow.svg)):

![End-to-End MLOps Architecture & Execution Boundaries](../diagrams/end_to_end_mlops_architecture.svg)

![GitHub Actions CI/CD/CT & Branching Flow](../diagrams/cicd_gitops_flow.svg)

```mermaid
flowchart LR
    classDef ci fill:#eff6ff,stroke:#1d4ed8,stroke-width:2px,color:#1e3a8a
    classDef train fill:#eef2ff,stroke:#4338ca,stroke-width:2px,color:#312e81
    classDef cd fill:#ecfdf5,stroke:#047857,stroke-width:2px,color:#064e3b
    classDef ct fill:#fff1f2,stroke:#be123c,stroke-width:2px,color:#881337

    WF1["1-ingest-clean.yml<br/>(Cloud CI: push / pull_request)<br/>make install & ingest-clean & test<br/>Pandera + Leakage Drop + Pytest"]:::ci
    WF2["2-train-register.yml<br/>(In-Cluster KinD Runner / Fallback)<br/>make train (scripts/pipeline.sh train)<br/>R² >= 0.80 Gate + MLflow v2 + ONNX"]:::train
    WF3["3-build-deploy.yml<br/>(Cloud CD: workflow_run on main)<br/>make docker-build-push & gitops-promote<br/>Kustomize newTag + [skip ci] Commit"]:::cd
    ARGO["ArgoCD + 3-Node KinD Cluster<br/>k8s/overlays/kind (2 Anti-Affinity Pods)<br/>NGINX Ingress + GET /health/deep Canary"]:::cd
    WF4["4-drift-retrain.yml<br/>(In-Cluster Runner: Cron / Dispatch)<br/>make drift-retrain (Evidently AI)<br/>drift_report.html"]:::ct

    WF1 -->|"cleaned-mica-dataset<br/>(workflow_run)"| WF2
    WF2 -->|"mica-onnx-model-artifacts<br/>(workflow_run)"| WF3
    WF3 -->|"GitOps Sync"| ARGO
    ARGO -.->|"Inference Logs vs<br/>reference_data.csv"| WF4
    WF4 ==>|"If Drift >= 30%<br/>gh workflow run"| WF2
```

1. **Stage 1 — CI Ingestion & Contract Validation (`1-ingest-clean.yml` → `make ingest-clean && make test` on `ubuntu-latest`):**
   Runs on push/PR to `main` and `feature/**`. Executes `src/generate_data.py` and `src/clean_preprocess.py`, verifies removal of `house_id` and `latent_exposure`, validates the Pandera schema, runs `pytest -v`, and uploads `data/processed/clean_mica.csv` as an immutable workflow artifact.
2. **Stage 2 — Hybrid In-Cluster Model Training, MLflow Registry & ONNX Export (`2-train-register.yml` → `make train` / `scripts/pipeline.sh train`):**
   Triggered via `workflow_run` after Workflow 1 succeeds (or via `workflow_dispatch` from Stage 4 drift retraining). A lightweight `select-runner` job queries the GitHub Actions Runner API: when the in-cluster self-hosted runner pod (`k8s/infra/github-runner.yaml`, label `kind-cluster`) is online inside the KinD cluster, training executes **directly inside the Kubernetes cluster** and logs hyperparameters, metrics, registered model versions (`donegal-mica-rf-onnx`), and ONNX artifacts over HTTP to the standalone in-cluster **MLflow v2 server** (`k8s/infra/mlflow.yaml`, configured with `--serve-artifacts` and a `PersistentVolumeClaim`, removing any need for external MinIO/S3 object storage). If the local KinD cluster is powered down, the job automatically falls back to `ubuntu-latest`. Enforces the **`R2 >= 0.80` quality gate** before uploading `artifacts/model.onnx` and `artifacts/reference_data.csv`.
3. **Stage 3 — Container Build & Kustomize GitOps CD (`3-build-deploy.yml` → `make docker-build-push && make gitops-promote` on `ubuntu-latest`):**
   Triggered via `workflow_run` after Workflow 2 succeeds. `scripts/pipeline.sh docker-build-push` builds and pushes the multi-stage Docker image (`l00204886/donegal-mica-api:${GITHUB_SHA}` and `:latest`) to Docker Hub, while `scripts/pipeline.sh gitops-promote` updates `newTag` in `k8s/base/kustomization.yaml` and `k8s/overlays/kind/kustomization.yaml`, validates the rendered manifests with `kubectl kustomize k8s/overlays/kind`, and commits `[skip ci]` to `main` for ArgoCD synchronization.
4. **Stage 4 — Hybrid In-Cluster Continuous Monitoring, Drift Detection & Automated Retraining (`4-drift-retrain.yml` → `make drift-retrain` / `scripts/pipeline.sh drift-retrain`):**
   - **Runtime Observability & Deep Canary Health:** In production, `src/app.py` logs every prediction to `data/inference_logs.csv`, exposes Prometheus metrics at `GET /metrics` (`mica_predictions_total`, `mica_prediction_latency_seconds`, `mica_health_check_failures_total`, feature gauges), and serves `GET /health/deep`. Unlike superficial HTTP 200 pings, `/health/deep` runs a **real synthetic canary prediction** (`year_built=2004`, `supplier_risk=0.90`, `crack_severity=8.0`) through the ONNX Runtime session, verifying a finite score in `[0.0, 10.0]` before marking the Kubernetes pod ready.
   - **Closed-Loop Evidently Retraining:** Executed on a weekly cron schedule (`0 2 * * 1`) or manual dispatch. `src/drift_monitor.py` uses **Evidently (`DataDriftPreset`)** to compare live/simulated feature distributions against `artifacts/reference_data.csv`, publishes `artifacts/drift_report.html`, and exports `DRIFT_DETECTED=true` when `drifted_columns_share >= 0.30`. When drift is detected, the workflow automatically executes `gh workflow run 2-train-register.yml`, closing the Continuous Training (CT) loop.

---

## 5. References

1. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems*. Advances in Neural Information Processing Systems (NeurIPS), 28, 2503–2511.
2. Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access, 11, 31866–31879.
3. National Standards Authority of Ireland (NSAI). (2018). *I.S. 465:2018 — Assessment, testing and categorisation of damaged buildings incorporating concrete blocks containing certain deleterious materials and amendment 1:2020*.
4. Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Parkhe, P., Xie, M., Zumar, C., et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. IEEE Data Engineering Bulletin, 41(4), 39–45.
5. Bantilan, N. (2020). *Pandera: Statistical Data Validation of Pandas Dataframes*. Proceedings of the 19th Python in Science Conference (SciPy 2020), 116–124.
6. ONNX Runtime Developers. (2024). *ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator*. https://onnxruntime.ai
7. Evidently AI. (2024). *Evidently: Open-Source Machine Learning and LLM Observability Framework*. https://docs.evidentlyai.com
