# Antigravity Prompt: Complete Donegal Mica Risk MLOps Example

Copy and paste everything inside the **Prompt to Paste into Antigravity** section below into your Antigravity agent to generate a complete, runnable example using CSV files, MLflow, MinIO, ONNX, a Flask UI + advanced `/health/deep` endpoint, GitHub Actions, Docker Hub, and ArgoCD on a local KinD cluster.

---

## Prompt to Paste into Antigravity

```text
Build a complete, working, end-to-end MLOps example project in Python for **Donegal Mica Risk Prediction**, designed to run locally and deploy to a **KinD (Kubernetes in Docker)** cluster via **GitHub Actions**, **Docker Hub**, and **ArgoCD**.

Follow these exact requirements and create all files with full, runnable implementations (no placeholders or TODOs):

### 1. Core Design Decisions
- **CSV-Only Storage (No Databases):** Use CSV files everywhere (`data/raw/mica_houses.csv`, `data/processed/clean_mica.csv`, `artifacts/reference_data.csv`, and `data/inference_logs.csv`). Do not use SQLite, PostgreSQL, or any database.
- **Model-Baked Container Pattern:** Train a `RandomForestRegressor` in Python, log parameters/metrics/lineage to **MLflow**, enforce an R2 quality gate (`>= 0.80`), export the model to **ONNX** (`artifacts/model.onnx`), and bake `artifacts/model.onnx` + `artifacts/reference_data.csv` directly into the Flask Docker image (`eamonfoy/donegal-mica-api`).
- **Leakage Prevention:** `latent_exposure` (an unobservable real-world stand-in) is used to generate realistic synthetic target scores (`mica_risk_score`), and `house_id` is a row identifier. Both `house_id` and `latent_exposure` MUST be dropped during cleaning/preprocessing before model training.
- **4 GitHub Actions Workflows:** Create four distinct workflows in `.github/workflows/`:
  1. `1-ingest-clean.yml` — Generates/validates raw CSV, runs cleaning + Pandera schema checks, runs `pytest`, and uploads `data/processed/clean_mica.csv` as an artifact.
  2. `2-train-register.yml` — Runs after `1-ingest-clean.yml` (or via `workflow_dispatch` from drift retraining), trains the model, logs MLflow lineage/metrics, exports `artifacts/model.onnx` and `artifacts/reference_data.csv`, and uploads them as artifacts.
  3. `3-build-deploy.yml` — Runs after `2-train-register.yml` on `main`, logs into Docker Hub (`DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN`), builds and pushes `eamonfoy/donegal-mica-api:${{ github.sha }}` and `:latest`, updates the image tag in `k8s/base/deployment.yaml`, and commits back to `main` with `[skip ci]`.
  4. `4-drift-retrain.yml` — Runs on schedule (`cron`) or `workflow_dispatch`, executes `src/drift_monitor.py` using Evidently to check drift between `artifacts/reference_data.csv` and live/simulated data, saves an HTML drift report artifact, and triggers `2-train-register.yml` via `gh workflow run` if drift exceeds threshold.

---

### 2. Exact Repository Structure to Generate
Create all of the following files:

- `requirements.txt`
- `Dockerfile`
- `kind-config.yaml`
- `README.md`
- `data/raw/.gitkeep`
- `data/processed/.gitkeep`
- `artifacts/.gitkeep`
- `src/generate_data.py`
- `src/clean_preprocess.py`
- `src/train.py`
- `src/drift_monitor.py`
- `src/app.py`
- `src/templates/index.html`
- `tests/test_pipeline.py`
- `k8s/base/deployment.yaml`
- `k8s/base/service.yaml`
- `k8s/base/servicemonitor.yaml`
- `k8s/infra/minio-mlflow.yaml`
- `k8s/argocd-app.yaml`
- `.github/workflows/1-ingest-clean.yml`
- `.github/workflows/2-train-register.yml`
- `.github/workflows/3-build-deploy.yml`
- `.github/workflows/4-drift-retrain.yml`

---

### 3. Detailed Specifications for Each Component

#### A. `src/generate_data.py`
- Generate 500 rows saved to `data/raw/mica_houses.csv` with columns:
  - `house_id` (`1`–`500`)
  - `year_built` (`1970`–`2024`: low pre-1985, rising in 1990s, peaking around 2004, tailing off post-2020)
  - `supplier_risk` (`0.0`–`1.0`)
  - `distance_to_risk_zone_km` (`0.0`–`80.0`)
  - `rainfall_index` (`0.0`–`1.0`)
  - `distance_to_coast_km` (`0.0`–`50.0`)
  - `latent_exposure` (`0.0`–`1.0`, unobservable root cause stand-in)
  - `crack_severity` (`0.0`–`10.0`)
  - `mica_risk_score` (`0.0`–`10.0`, target variable)
- Inject dirty data defects so cleaning has real work to do:
  - Set 15 rows of `rainfall_index` to `NaN`
  - Set 10 rows of `crack_severity` to `-1.0`
  - Append 5 duplicate rows (with existing `house_id` values)

#### B. `src/clean_preprocess.py`
- Read `data/raw/mica_houses.csv`.
- Drop duplicates by `house_id` (keeping first).
- Replace `crack_severity` values `< 0` or `> 10` with `NaN`, and impute missing `crack_severity` and `rainfall_index` using column medians.
- Drop `house_id` and `latent_exposure`.
- Validate the cleaned DataFrame using `pandera.pandas` (`DataFrameSchema` checking types and valid ranges for all remaining 7 columns).
- Write `data/processed/clean_mica.csv` and print a deterministic SHA-256 lineage hash of the dataset.

#### C. `src/train.py`
- Load `data/processed/clean_mica.csv`, separate `mica_risk_score` as target `y` and the 6 input features as `X`:
  `["year_built", "supplier_risk", "distance_to_risk_zone_km", "rainfall_index", "distance_to_coast_km", "crack_severity"]`
- Split 80/20 (`random_state=42`), train a `RandomForestRegressor`, compute `rmse`, `mae`, and `r2`.
- Configure MLflow via `MLFLOW_TRACKING_URI` (defaulting to local `./mlruns`) and optionally MinIO/S3 env vars (`MLFLOW_S3_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`). Log params, metrics, dataset SHA-256 lineage tag, git SHA tag, and register/log the model.
- Enforce quality gate: raise `RuntimeError` if `r2 < 0.80`.
- Export `artifacts/model.onnx` using `skl2onnx` (`FloatTensorType([None, 6])`) and save `X_train` to `artifacts/reference_data.csv`.

#### D. `src/drift_monitor.py`
- Compare `artifacts/reference_data.csv` against a current CSV (`--current-csv`, defaulting to `data/inference_logs.csv` if present and non-empty, or generating a realistic current sample / simulated drifted sample when `--simulate-drift` is passed).
- Use `evidently` (`Report` with `DataDriftPreset` or drift metrics) to generate `artifacts/drift_report.html` and print a JSON/text summary containing `drift_detected: bool` and `drifted_columns_share: float`.
- Exit with status code `2` when `drift_detected` is `True` (or print a clear flag `DRIFT_DETECTED=true` to `$GITHUB_OUTPUT` so `4-drift-retrain.yml` can trigger `2-train-register.yml`).

#### E. `src/app.py` and `src/templates/index.html`
- Load `artifacts/model.onnx` with `onnxruntime.InferenceSession`.
- Implement routes:
  1. `GET /`: Serves `src/templates/index.html`.
  2. `POST /predict`: Validates JSON payload for the 6 features, runs ONNX inference, computes `mica_risk_score` (clamped `0`–`10`), `risk_tier` (`"LOW"` `< 4.0`, `"MODERATE"` `4.0`–`6.99`, `"HIGH"` `>= 7.0`), and `remediation_priority` (`score >= 7.0`). Appends the prediction record to `data/inference_logs.csv` (creating parent dir/file if needed) and updates Prometheus counters/histograms/gauges.
  3. `GET /health`: Fast basic liveness check returning `200 OK` with `{"status": "ok"}`.
  4. `GET /health/deep`: **Advanced health endpoint that tests the prediction pipeline**:
     - Verifies `artifacts/model.onnx` exists and `session` is initialized.
     - Runs a real canary prediction through the ONNX model using a known reference input payload (`year_built: 2004`, `supplier_risk: 0.9`, `distance_to_risk_zone_km: 5.0`, `rainfall_index: 0.85`, `distance_to_coast_km: 3.0`, `crack_severity: 8.0`).
     - Verifies the output is finite and within `[0.0, 10.0]` and measures `canary_latency_ms`.
     - Increments `mica_health_check_failures_total` on failure and returns `200 OK` (`status: "healthy"`) on success or `503 Service Unavailable` (`status: "unhealthy"`) on failure.
  5. `GET /metrics`: Returns `prometheus_client.generate_latest()` with `CONTENT_TYPE_LATEST`.
- In `src/templates/index.html`:
  - Build a clean, modern UI (Tailwind CSS via CDN) tailored to Donegal Mica Risk assessment.
  - Include **4 one-click sample buttons** that populate inputs and immediately call `POST /predict`:
    1. *2004 Buncrana High-Risk* (`2004`, `0.92`, `4.5`, `0.88`, `2.0`, `8.5`)
    2. *2012 Letterkenny Moderate-Risk* (`2012`, `0.45`, `28.0`, `0.65`, `18.0`, `4.2`)
    3. *1978 Donegal Town Safe Baseline* (`1978`, `0.05`, `62.0`, `0.55`, `12.0`, `0.8`)
    4. *2023 Post-Regulation New Build* (`2023`, `0.08`, `15.0`, `0.72`, `8.0`, `0.3`)
  - Include interactive sliders/inputs for all 6 features, a visual risk score bar + tier badge (`LOW` / `MODERATE` / `HIGH`), and a **"Run Advanced Health Check (`/health/deep`)"** button that displays the live canary test result and latency in the UI.

#### F. Tests, Docker, KinD & ArgoCD Manifests
- `tests/test_pipeline.py`: Test data generation, cleaning + Pandera schema, leakage column removal (`house_id` and `latent_exposure` absent from `clean_mica.csv`), training + ONNX export, `GET /health`, `GET /health/deep` (verifying canary prediction output), and `POST /predict`.
- `Dockerfile`: Multi-stage build using `python:3.11-slim`, installs `requirements.txt`, runs data/training or copies `artifacts/model.onnx` and `artifacts/reference_data.csv`, exposes port `5000`, and starts Gunicorn (`gunicorn --bind 0.0.0.0:5000 --workers 2 src.app:app`).
- `kind-config.yaml`: KinD cluster config with extra port mappings (`8080` -> `30080`, `8443` -> `30443`, `3000` -> `30300`).
- `k8s/base/deployment.yaml`, `k8s/base/service.yaml`, `k8s/base/servicemonitor.yaml`, `k8s/infra/minio-mlflow.yaml`, and `k8s/argocd-app.yaml`: Valid Kubernetes & ArgoCD manifests for deploying `eamonfoy/donegal-mica-api:latest` (updated automatically by CI) alongside MinIO and MLflow in KinD.

---

### 4. Post-Generation Verification Commands
After creating all files, run these commands in the terminal and fix any issues until everything passes:
1. `pip install -r requirements.txt`
2. `python src/generate_data.py`
3. `python src/clean_preprocess.py`
4. `python src/train.py`
5. `pytest -v`
```