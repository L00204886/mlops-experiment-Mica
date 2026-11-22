# MLOps Assessment Report: Donegal Mica Structural Risk Platform

**Student:** Eamon Foy | **Module:** Big Data Architecture & MLOps | **Assessment:** End-to-End MLOps Pipeline Specification (2 Pages)

---

## 1. Introduction & Details of Use Case

Defective concrete blocks containing excessive free muscovite mica have caused widespread structural degradation across residential properties in County Donegal, Ireland. Engineers assessing properties under the *I.S. 465:2018* protocol evaluate construction era, quarry supply-chain exposure, Atlantic freeze-thaw weathering, and visible cracking to determine remediation urgency.

This project designs and implements an automated, reproducible **Donegal Mica Structural Risk Prediction Platform** that predicts a continuous `mica_risk_score` (`0.0` to `10.0`) and classifies properties into actionable remediation tiers (`LOW` `< 4.0`, `MODERATE` `4.0–6.99`, and `HIGH` `>= 7.0` with `remediation_priority = True`), structured into single-responsibility Python packages (`src/{common,data,training,inference,monitoring}/`).

### Dataset Design, Quality Defects & Target Leakage Prevention
To avoid external database overhead while exercising realistic data engineering controls, the platform uses deterministic CSV artifacts across all stages:
- **Raw Data Generation (`src/data/generate.py` → `data/raw/mica_houses.csv`):** Synthesizes Donegal housing records (`DATA_ROWS=500`) reflecting the historical construction risk curve (`year_built` `1970–2024`: low risk pre-1985, rising through the 1990s boom, peaking around 2004, and dropping post-2020 following stricter aggregate regulations), alongside `supplier_risk` (`0–1`), `distance_to_risk_zone_km` (`0–80`), `rainfall_index` (`0–1`), `distance_to_coast_km` (`0–50`), `latent_exposure` (`0–1`), `crack_severity` (`0–10`), and target `mica_risk_score` (`0–10`). To test pipeline resilience, the generator injects **15 missing (`NaN`) `rainfall_index` values**, **10 invalid (`-1.0`) `crack_severity` sensor anomalies**, and **5 duplicate `house_id` records** (505 raw rows total).
- **Preprocessing, Imputation & Leakage Removal (`src/data/clean.py` → `data/processed/clean_mica.csv`):** Deduplicates records by `house_id`, masks out-of-range `crack_severity` values (`< 0` or `> 10`) to `NaN`, and imputes missing values using robust column medians. Critically, **`house_id` and `latent_exposure` are dropped prior to training**: because `latent_exposure` represents unobservable laboratory core-sample mica mineralogy unavailable at initial visual survey time, retaining it would cause severe **target leakage**. A strict **Pandera** `DataFrameSchema` validates the types and bounds of all 7 remaining columns before writing `clean_mica.csv` and emitting a deterministic **SHA-256 dataset lineage hash**.

---

## 2. MLOps Strategy Employed (Stages, Tooling & Model-Baked vs. Fetched Design)

While the assessment specification requires at least 4 pipeline stages, this platform implements **all 6 MLOps stages**:
1. **Data Acquisition & Preprocessing:** Automated defect cleaning, leakage removal, Pandera contract validation, and SHA-256 hashing (`src/data/`).
2. **Model Training & Testing:** An 80/20 split (`random_state=42`) and 5-fold cross-validation train a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`) in `src/training/train.py`, evaluating `RMSE`, `MAE`, and `R2`, enforcing a **quality gate (`R2 >= 0.80`)**, registering `@testing` in stock **MLflow v2**, and verifying all pipeline stages via `pytest` (`tests/test_pipeline.py`).
3. **Model Deployment:** Slim single-stage Docker packaging (`docker/Dockerfile` installing the 5 runtime packages in `requirements/serving.txt`) serving a Gunicorn + Flask microservice (`src/inference/{app,api,ui}.py`) deployed via dual **Kustomize** overlays (`k8s/overlays/testing` and `k8s/overlays/production`) onto a **3-node KinD cluster** (`1 control-plane` terminating `mkcert` **HTTPS `:443`** via NGINX Ingress + `2 worker nodes` running anti-affinity serving replicas) reconciled by **ArgoCD**.
4. **Continuous Integration (CI):** Unified `Makefile`, `.env` portability, and modular shell scripts (`scripts/`) executed identically on local developer machines and GitHub Actions runners (`requirements/pipeline.txt`).
5. **Continuous Delivery (CD):** Semantic Docker Hub publication (`l00204886/donegal-mica-api:v1.2.<N>-g<sha7>`, `v1.2.<N>`, `latest`), 5-check `testing` namespace validation (`src/training/validate_gate.py`), MLflow `@testing` → `@production` promotion, and exact-tag Kustomize GitOps rollout.
6. **Continuous Training & Monitoring (CT/CM):** Live CSV inference logging (`data/inference_logs.csv`), **Prometheus & Grafana** observability (`src/monitoring/metrics.py`), canary readiness probes (`/health/deep`), an interactive `/monitor` auto-retrain simulator (`src/monitoring/simulator.py`), and **Evidently** statistical drift detection (`src/monitoring/drift_cli.py`).

### Architectural Decision: Model-Baked ONNX Container vs. Model-Fetched Pattern
A central MLOps design decision is whether the serving container should **fetch** the model dynamically at startup from a remote store (e.g., S3/MinIO) or **bake** the validated model directly into the immutable container image during CI/CD:

| Dimension | Model-Baked ONNX Pattern (Chosen Strategy) | Model-Fetched Pattern (Runtime S3/MLflow Pull) |
| :--- | :--- | :--- |
| **Pod Startup & Resilience** | **Zero external runtime dependencies.** Pods start in milliseconds without cold-start S3/registry network timeouts inside KinD. | Vulnerable to startup failures if the artifact store or credentials are unreachable during pod scaling. |
| **Inference Runtime** | **ONNX Runtime (`model.onnx`)** executes a deterministic C++ CPU graph using only 5 runtime packages (`requirements/serving.txt`), omitting heavy training dependencies (`scikit-learn`, `mlflow`, `evidently`). | Typically requires bundling matching `scikit-learn`/`pickle` training libraries inside the serving container. |
| **Rollbacks & GitOps Audit** | **1:1 immutable coupling** between `v1.2.<N>-g<sha7>` image tag, Git commit SHA, code, and SHA-256 verified `model.onnx`. Rolling back in Git rolls back code and model atomically. | Code version and fetched model version can desynchronize unless pinned strictly via external config. |

We therefore adopt a **Hybrid Lineage + Model-Baked ONNX Strategy**: **MLflow** tracks every run and `@testing` → `@production` registry promotion, while `skl2onnx` compiles passing models into `artifacts/model.onnx` baked alongside `artifacts/reference_data.csv` into `docker/Dockerfile`.

---

## 3. Branching Strategy (GitHub Flow with Dual-Overlay GitOps Promotion)

The repository enforces **GitHub Flow + Staged GitOps Trunk Promotion**:
- **`feature/*` Branches:** Used for feature engineering, model tuning, or API updates. Pushing to `feature/**` or opening a Pull Request to `main` triggers **Workflow 1 (`1-ingest-clean.yml`)**, executing data synthesis, Pandera schema validation, and the env-driven `pytest` suite (`tests/test_pipeline.py`). Merges to `main` require green CI checks.
- **`main` Branch (Trunk & GitOps Source of Truth):** Merging into `main` triggers **Workflow 1 → Workflow 2 → Workflow 3**. Candidate images (`v1.2.<N>-g<sha7>`) are committed first to `k8s/overlays/testing/kustomization.yaml` (`[skip ci]`), validated live in the `testing` namespace, and—only after all 5 checks pass—promoted to `k8s/overlays/production/kustomization.yaml` (`[skip ci]`) for **ArgoCD** synchronization.

---

## 4. Detailed Workflows for CI/CD and CT/CM

The pipeline is decomposed into **four modular GitHub Actions workflows** in `.github/workflows/` (visual overview in [`docs/end_to_end_mlops_architecture.svg`](../docs/end_to_end_mlops_architecture.svg)):

![Donegal Mica MLOps Pipeline Architecture](../docs/end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data Ingestion & Prep<br/>(Pandera & Leakage Drop)"] --> S2["02. Model Training<br/>(MLflow @testing & ONNX)"]
    S2 --> S3["03. Testing Namespace Gate<br/>(5-Check Gate -> MLflow @production)"]
    S3 --> S4["04. Production Namespace<br/>(2 Anti-Affinity Pods • HTTPS :443)"]
    S4 --> S5["05. Continuous Monitoring<br/>(Prometheus, /monitor & Evidently)"]
    S5 -->|"Drift >= 30% -> Retrain"| S1
```

1. **Stage 1 — CI Ingestion & Contract Validation (`1-ingest-clean.yml` → `make ingest-clean && make test` on `ubuntu-latest`):**
   Runs on push/PR to `main` and `feature/**`. Executes `src/data/generate.py` and `src/data/clean.py`, verifies removal of `house_id` and `latent_exposure`, validates the Pandera contract, runs `pytest -v` (4 isolated stage tests), and uploads `data/processed/clean_mica.csv`.
2. **Stage 2 — Hybrid In-Cluster Model Training, MLflow `@testing` Registry & ONNX Export (`2-train-register.yml` → `make train`):**
   Triggered via `workflow_run` after Workflow 1 succeeds (or `workflow_dispatch` from drift retraining). A `select-runner` job routes execution to the in-cluster KinD runner pod (`k8s/infra/github-runner.yaml`) when online (falling back automatically to `ubuntu-latest`), logging parameters, 5-fold CV + holdout metrics, and registered model versions (`donegal-mica-api` aliased `@testing` with `semver`/`release`/`image` tags) to the in-cluster **MLflow v2 server** (`https://mlflow.localtest.me`, `--serve-artifacts` PVC). Enforces **`R2 >= 0.80`** before exporting `artifacts/model.onnx` and `artifacts/reference_data.csv`.
3. **Stage 3 — Slim Container Build, 5-Check `testing` Gate & `production` GitOps Promotion (`3-build-deploy.yml`):**
   Triggered after Workflow 2 succeeds. `make docker-build-push` builds `docker/Dockerfile` and pushes `v1.2.<N>-g<sha7>`, `v1.2.<N>`, and `latest` to Docker Hub. `make deploy-testing` rolls out the candidate to the `testing` namespace (`https://mica-test.localtest.me`). `make validate-testing` runs `src/training/validate_gate.py` (**5 checks**: `/health` + `/health/deep` canary, 4 Donegal golden property scenarios + monotonic risk ordering, `HTTP 400` negative contract rejection, Prometheus `/metrics` scrape, and ONNX SHA-256 cryptographic provenance alignment). Passing all 5 checks promotes MLflow `@testing` → **`@production`** and unlocks `make promote-production` to roll out the exact validated `newTag` to `k8s/overlays/production` (`https://mica-prod.localtest.me`).
4. **Stage 4 — Continuous Observability, Drift Detection & Automated Retraining (`4-drift-retrain.yml` → `make drift-retrain`):**
   - **Runtime Observability & Canary Readiness:** In production, `src/inference/api.py` and `src/monitoring/metrics.py` log predictions to `data/inference_logs.csv`, expose Prometheus metrics + KS drift gauges scraped by Prometheus/Grafana (`https://grafana.localtest.me`), and verify live ONNX inference on every `/health/deep` readiness probe.
   - **Closed-Loop Evidently Retraining:** Executed weekly (`0 2 * * 1`), manually, or via `/monitor`. `src/monitoring/drift_cli.py` runs **Evidently (`DataDriftPreset`)** against `artifacts/reference_data.csv`, publishes `artifacts/drift_report.html`, and triggers `gh workflow run 2-train-register.yml` whenever `drifted_columns_share >= 0.30`.

---

## 5. References

1. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems*. Advances in Neural Information Processing Systems (NeurIPS), 28, 2503–2511.
2. Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access, 11, 31866–31879.
3. National Standards Authority of Ireland (NSAI). (2018). *I.S. 465:2018 — Assessment, testing and categorisation of damaged buildings incorporating concrete blocks containing certain deleterious materials and amendment 1:2020*.
4. Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Parkhe, P., Xie, M., Zumar, C., et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. IEEE Data Engineering Bulletin, 41(4), 39–45.
5. Bantilan, N. (2020). *Pandera: Statistical Data Validation of Pandas Dataframes*. Proceedings of the 19th Python in Science Conference (SciPy 2020), 116–124.
6. ONNX Runtime Developers. (2024). *ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator*. https://onnxruntime.ai
7. Evidently AI. (2024). *Evidently: Open-Source Machine Learning and LLM Observability Framework*. https://docs.evidentlyai.com
