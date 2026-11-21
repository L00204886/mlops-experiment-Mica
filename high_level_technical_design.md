# High-Level Technical Design: Donegal Mica Risk MLOps Platform

## 1. Architectural Overview
The platform implements a decoupled, reproducible MLOps pipeline for predicting Donegal housing mica remediation risk (`mica_risk_score`, scale `0` to `10`) using CSV-backed data stages, MLflow lineage tracking, a **model-baked ONNX Flask container**, GitHub Actions CI/CD and continuous retraining, and GitOps deployment via **ArgoCD** onto a local **KinD** cluster.

```text
[Synthetic CSV Generator] -> (data/raw/mica_houses.csv)
         |
         v  Stage 1: Clean & Validate (Pandera + Leakage Removal)
(data/processed/clean_mica.csv + Lineage SHA)
         |
         v  Stage 2: Train & Export (Model + MLflow + ONNX)
(artifacts/model.onnx + reference_data.csv) -> [GitHub Actions CI]
         |                                             |
         |                                             v  Stage 3: Build & Push
         |                                  [Docker Hub: l00204886/donegal-mica-api]
         |                                             |
         |                                             v  Update Manifest Tag
         |                                  [Git Repo: k8s/base/deployment.yaml]
         |                                             |
         |                                             v  Automated Sync
         |                                  [ArgoCD -> Local KinD Cluster]
         |                                             |
         v                                             v
[Evidently Drift Check] <─── [Flask API (/predict, /health/deep, /metrics, UI)]
         |                                             ^
         └──── (If Drift > Threshold) ───> [Stage 4: Trigger Retraining Workflow]
```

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