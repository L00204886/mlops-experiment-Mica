# High-Level Technical Design: Donegal Mica Risk MLOps Platform

## 1. Architectural Overview
The platform implements a decoupled, reproducible MLOps pipeline for predicting Donegal housing mica remediation risk (`mica_risk_score`, scale `0` to `10`) using CSV-backed data stages, portable **`.env` environment configuration**, **MLflow v2** lineage and gated model registry management (`@candidate` → `@production`), a **model-baked ONNX Flask container**, GitHub Actions CI/CD and continuous retraining (orchestrated via a unified `Makefile` and `scripts/`), and declarative **Kustomize** GitOps deployment via **ArgoCD** across isolated **`testing`** and **`production`** namespaces on a local **3-Node KinD** cluster.

![Donegal Mica MLOps Pipeline Architecture](diagrams/end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data Ingestion & Prep<br/>(Pandera & Leakage Drop)"] --> S2["02. Model Training<br/>(MLflow @candidate & ONNX)"]
    S2 --> S3["03. Testing Namespace Gate<br/>(4-Gate Check -> MLflow @production)"]
    S3 --> S4["04. Production Namespace<br/>(2 Anti-Affinity Pods on KinD)"]
    S4 --> S5["05. Continuous Monitoring<br/>(Canary Probe & Evidently Drift)"]
    S5 -->|"Drift >= 30% -> Retrain"| S1
```

---

## 2. Portable Configuration (`.env`) & Data / Feature Design
* **Centralized `.env` Portability (`.env.example` & `scripts/configure_env.sh`):** All repository identifiers (`GITHUB_USER`, `REPO_NAME`), Docker Hub settings (`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `IMAGE_NAME`), Kubernetes topology (`CLUSTER_NAME`, `TESTING_NAMESPACE`, `PRODUCTION_NAMESPACE`, Ingress hosts), and MLOps gates (`MIN_R2`, `DRIFT_THRESHOLD`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_MODEL_NAME`) live in `.env`. Running `make configure` synchronizes all Kubernetes, Kustomize, KinD, and ArgoCD YAML manifests automatically, while `make github-secrets` pushes variables and secrets to GitHub Actions via the `gh` CLI.
* **Raw Dataset (`data/raw/mica_houses.csv`):** 500 synthetic records reflecting the Donegal timeline (`year_built` `1970` to `2024`: low risk pre-1985, rising through the 1990s, peaking around 2004, tailing off post-2020), `supplier_risk` (`0` to `1`), `distance_to_risk_zone_km` (`0` to `80`), `rainfall_index` (`0` to `1`), `distance_to_coast_km` (`0` to `50`), `latent_exposure` (`0` to `1`), `crack_severity` (`0` to `10`), and target `mica_risk_score` (`0` to `10`). Intentional data quality defects (15 missing `rainfall_index` rows, 10 out-of-range `-1.0` `crack_severity` rows, and 5 duplicate `house_id` rows) are injected so preprocessing has real anomalies to resolve.
* **Preprocessing & Leakage Prevention (`src/clean_preprocess.py`):** Deduplicates by `house_id`, repairs out-of-bounds `crack_severity`, applies median imputation, and **drops `house_id` and `latent_exposure`** prior to training because `latent_exposure` represents an unobservable laboratory core-sample stand-in rather than an available visual survey feature.
* **Contract Enforcement & Lineage:** A **Pandera** `DataFrameSchema` enforces column types and value bounds before writing `data/processed/clean_mica.csv`. A deterministic SHA-256 dataset hash and native `mlflow.data` lineage inputs are recorded on every MLflow run.

---

## 3. Model Lifecycle, Gated MLflow Registry & Multi-Namespace Serving
* **Stage 2 Training & `@candidate` Registration (`src/train.py`):** Trains a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`) on an 80/20 train/test split with 5-fold cross-validation (`CV R² = 0.9697 ± 0.0125`), enforces a holdout quality gate (`Holdout R² = 0.9454 >= 0.80`), logs diagnostic plots and `ModelSignature` to the in-cluster **MLflow v2 server** (`--serve-artifacts` on a Kubernetes PVC), compiles the model to **ONNX** (`artifacts/model.onnx`), and registers the new model version in MLflow with the **`@candidate`** (and **`@staging`**) alias (`artifacts/model_metadata.json`).
* **Model-Baked Container (`ONNX` + `Flask` + `Gunicorn`):** `artifacts/model.onnx` and `artifacts/reference_data.csv` are baked directly into the multi-stage Docker image (`l00204886/donegal-mica-api:<git-sha>`), eliminating cold-start network artifact fetches inside Kubernetes pods and providing sub-millisecond deterministic CPU inference via `onnxruntime`.
* **Stage 3B Pre-Production Validation in the `testing` Namespace (`src/validate_testing_env.py`):** Before any model or container reaches production, the candidate image is deployed via `k8s/overlays/testing` to the **`testing` Kubernetes namespace** (`1 replica`, exposed at `http://mica-test.localtest.me:8080`). `make validate-testing` executes 4 mandatory checks against the `testing` environment:
  1. **Liveness & Deep Canary Probe:** Verifies `GET /health` (`200 OK`) and `GET /health/deep` (`200 OK`, `status == "healthy"`, live 2004 high-risk canary prediction `8.61` in `~0.15 ms`).
  2. **4 Donegal Golden Property Scenarios:** Calls `POST /predict` across all 4 historical Donegal profiles (*2004 Buncrana High-Risk* → `HIGH`, *2012 Letterkenny Moderate-Risk* → `MODERATE`, *1978 Safe Baseline* → `LOW`, *2023 Post-Regulation New Build* → `LOW`) and asserts strict risk-score ordering (`High > Moderate > Low`).
  3. **Negative Contract Rejection Gate:** Sends out-of-bounds input (`year_built: 1800`) to `POST /predict` and asserts `HTTP 400 Bad Request`.
  4. **Prometheus Telemetry Scrape:** Queries `GET /metrics` and verifies `mica_predictions_total` and `mica_prediction_latency_seconds` are exported.
* **MLflow Promotion to `@production` & `production` Namespace Rollout:** Only when all 4 testing namespace checks pass does `src/validate_testing_env.py` log the validation metrics and `testing_validation_report.json` back into the MLflow run and promote the MLflow Model Registry aliases to **`@production`** and **`@champion`**, unlocking `make promote-production` to update `k8s/overlays/production/kustomization.yaml` (`namespace: production`, 2 anti-affinity replicas across `worker` and `worker2` at `http://mica.localtest.me:8080` and `http://localhost:8080`).

---

## 4. CI/CD, Dual-Overlay Kustomize GitOps & Continuous Training/Monitoring
* **GitHub Actions Workflows (All Invoking Unified `Makefile` Targets):**
  1. **Ingestion & Cleaning (`1-ingest-clean.yml` → `make ingest-clean && make test`):** Generates and cleans CSV data, verifies removal of `house_id` and `latent_exposure`, runs Pandera validation and `pytest` (`9/9` unit & integration tests), and uploads `data/processed/clean_mica.csv`.
  2. **Training & Candidate Registration (`2-train-register.yml` → `make train`):** Runs on the in-cluster self-hosted KinD runner pod (with automatic fallback to `ubuntu-latest`), trains the model, enforces `R² >= 0.80`, registers `@candidate` in MLflow, and uploads `artifacts/model.onnx`, `artifacts/reference_data.csv`, and `artifacts/model_metadata.json`.
  3. **Build, Validate in `testing` & Promote to `production` (`3-build-deploy.yml`):**
     - `make docker-build-push`: Builds and pushes the model-baked container image to Docker Hub.
     - `make deploy-testing`: Updates `k8s/overlays/testing/kustomization.yaml` (`namespace: testing`).
     - `make validate-testing`: Runs the 4-gate validation suite and promotes the MLflow model from `@candidate` to `@production` / `@champion`.
     - `make promote-production`: Updates `k8s/overlays/production/kustomization.yaml` (`namespace: production`) and commits both Kustomize overlays back to `main` with `[skip ci]`.
  4. **Drift & Retraining (`4-drift-retrain.yml` → `make drift-retrain`):** Uses **Evidently (`DataDriftPreset`)** to compare live/simulated feature distributions against `artifacts/reference_data.csv`, generates `artifacts/drift_report.html`, and triggers `2-train-register.yml` via `gh workflow run` when drift exceeds `DRIFT_THRESHOLD` (`30%`).
* **3-Node KinD & Dual-App ArgoCD Deployment (`k8s/argocd-app.yaml`):** **ArgoCD** watches `k8s/overlays/testing` (`donegal-mica-testing`) and `k8s/overlays/production` (`donegal-mica-production`) on `main` and reconciles the 3-node **KinD** cluster (`1 control-plane` hosting NGINX Ingress `:8080` + `2 serving-worker` nodes running the anti-affinity production pods, standalone MLflow server, and in-cluster runner).
