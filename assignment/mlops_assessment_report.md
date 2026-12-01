# MLOps Assessment Report: Donegal Mica Structural Risk Platform

**Student:** Eamon Foy | **Module:** Big Data Architecture & MLOps | **Assessment:** End-to-End MLOps Pipeline Specification (2 Pages)

---

## 1. Introduction & Details of Use Case

Concrete blocks containing excessive free muscovite mica have caused severe structural cracking across homes in County Donegal, Ireland. Under *I.S. 465:2018*, engineers assess construction era, quarry supply-chain history, Atlantic freeze-thaw exposure, and visible cracking to prioritise remediation.

This project implements a **Donegal Mica Structural Risk Prediction Platform** that predicts a continuous `mica_risk_score` (`0.0` to `10.0`) and assigns properties to three remediation tiers: `LOW` (`< 4.0`), `MODERATE` (`4.0–6.99`), and `HIGH` (`>= 7.0`, where `remediation_priority = True`). The codebase is split into five single-responsibility Python packages under `src/{common,data,training,inference,monitoring}/`.

### Dataset Design, Quality Defects & Target Leakage Prevention
All pipeline inputs and outputs are stored as versioned CSV artifacts rather than in an external database:
- **Raw Data Generation (`src/data/generate.py` → `data/raw/mica_houses.csv`):** Generates `DATA_ROWS=500` Donegal property records across the local construction timeline (`year_built` `1970–2024`: low risk pre-1985, rising during the 1990s boom, peaking around 2004, and falling after 2020 aggregate controls), alongside `supplier_risk` (`0–1`), `distance_to_risk_zone_km` (`0–80`), `rainfall_index` (`0–1`), `distance_to_coast_km` (`0–50`), `latent_exposure` (`0–1`), `crack_severity` (`0–10`), and target `mica_risk_score` (`0–10`). To test ingestion resilience, the generator injects 15 missing (`NaN`) `rainfall_index` values, 10 invalid (`-1.0`) `crack_severity` entries, and 5 duplicate `house_id` rows (505 raw rows total).
- **Preprocessing, Imputation & Leakage Removal (`src/data/clean.py` → `data/processed/clean_mica.csv`):** Deduplicates by `house_id`, converts out-of-range `crack_severity` values (`< 0` or `> 10`) to `NaN`, and imputes missing values with column medians. Both `house_id` and `latent_exposure` are dropped before training: `latent_exposure` represents laboratory core-sample mica content unavailable during an initial visual survey, so retaining it would cause target leakage. A **Pandera** `DataFrameSchema` validates the types and bounds of the 7 remaining columns before writing `clean_mica.csv` and its SHA-256 lineage hash.

---

## 2. MLOps Strategy Employed (Stages, Tooling & Model-Baked vs. Fetched Design)

The brief requires at least 4 pipeline stages; this platform implements all 6:
1. **Data Acquisition & Preprocessing:** Defect cleaning, leakage removal, Pandera contract validation, and SHA-256 hashing (`src/data/`).
2. **Model Training & Testing:** `src/training/train.py` uses an 80/20 split (`random_state=42`) and 5-fold cross-validation to fit a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`), logs `RMSE`, `MAE`, and `R2` to stock **MLflow v2**, enforces a holdout gate (`R2 >= 0.80`), registers `@testing`, and runs `pytest` (`tests/test_pipeline.py`).
3. **Model Deployment:** A single-stage container (`docker/Dockerfile` with the 5 runtime packages in `requirements/serving.txt`) serves Gunicorn and Flask (`src/inference/{app,api,ui}.py`) via **Kustomize** overlays (`k8s/overlays/testing`, `k8s/overlays/production`) on a 3-node **KinD** (Kubernetes in Docker) cluster: 1 `control-plane` node terminating `mkcert` HTTPS (`:443`) via NGINX Ingress and 2 workers running anti-affinity pods managed by **ArgoCD**.
4. **Continuous Integration (CI):** A shared `Makefile`, `.env`, and shell scripts (`scripts/`) run identical commands locally and in GitHub Actions (`requirements/pipeline.txt`).
5. **Continuous Delivery (CD):** Semantic tags (`l00204886/donegal-mica-api:v1.2.<N>-g<sha7>`, `v1.2.<N>`, `latest`) push to Docker Hub, pass 5 live checks in `testing` (`src/training/validate_gate.py`), promote MLflow `@testing` to `@production`, and roll out to `production`.
6. **Continuous Training & Monitoring (CT/CM):** Pods log predictions to `data/inference_logs.csv`, expose **Prometheus** and **Grafana** metrics (`src/monitoring/metrics.py`), run `/health/deep` canary checks, serve the `/monitor` retraining simulator (`src/monitoring/simulator.py`), and detect drift via **Evidently** (`src/monitoring/drift_cli.py`).

### Architectural Decision: Model-Baked ONNX Container vs. Model-Fetched Pattern
A central deployment decision is whether pods fetch model weights at startup from remote storage (such as S3 or MinIO) or bake the validated model into the image during CI/CD:

| Dimension | Model-Baked ONNX Pattern (Chosen Strategy) | Model-Fetched Pattern (Runtime S3/MLflow Pull) |
| :--- | :--- | :--- |
| **Pod Startup & Resilience** | Loads `model.onnx` from the container filesystem with no startup network calls to S3 or MLflow inside KinD. | Startup and scaling depend on artifact-store availability and runtime credentials. |
| **Inference Runtime** | **ONNX** (Open Neural Network Exchange) Runtime runs the compiled graph using 5 serving packages (`requirements/serving.txt`), omitting `scikit-learn`, `mlflow`, and `evidently`. | Typically bundles matching `scikit-learn` and `pickle` training libraries in the serving image. |
| **Rollbacks & GitOps Audit** | Couples each `v1.2.<N>-g<sha7>` tag to one Git SHA, code revision, and SHA-256 verified `model.onnx`, reverting code and model together on rollback. | Code and fetched model versions can desynchronise unless pinned externally. |

We therefore pair MLflow lineage (`@testing` → `@production`) with a model-baked image: `skl2onnx` compiles passing models to `artifacts/model.onnx`, copied alongside `artifacts/reference_data.csv` into `docker/Dockerfile`.

---

## 3. Branching Strategy (Trunk-Based `main` + Dedicated `gitops` State Branch)

The repository separates human application commits from machine-written Kubernetes state across three tiers:
- **Short-Lived PR Branches (`feat/*`, `fix/*`):** Opening a Pull Request to `main` triggers **Workflow 1 (`1-ingest-clean.yml`)** once per push with concurrency cancellation, gating merges on Pandera validation and `tests/test_pipeline.py`.
- **`main` Branch (Code Trunk):** Protected human-only commit history (`paths-ignore` skips docs-only pushes). Code merges chain **Workflow 1 → Workflow 2 → Workflow 3**.
- **`gitops` Branch (ArgoCD Deployment State):** Isolated manifest-only branch watched by **ArgoCD** (`targetRevision: gitops`). Stage 3 updates `k8s/overlays/testing/kustomization.yaml` (`v1.2.<N>-g<sha7>`) via an ephemeral `git worktree` and promotes that tag to `k8s/overlays/production/kustomization.yaml` only after all 5 `testing` checks pass, keeping `main` free of bot commits.

---

## 4. Detailed Workflows for CI/CD and CT/CM

Four GitHub Actions workflows in `.github/workflows/` automate the lifecycle (see [`docs/end_to_end_mlops_architecture.svg`](../docs/end_to_end_mlops_architecture.svg)):

![Donegal Mica MLOps Pipeline Architecture](../docs/end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data Ingestion & Prep<br/>(Pandera & Leakage Drop)"] --> S2["02. Model Training<br/>(MLflow @testing & ONNX)"]
    S2 --> S3["03. Testing Namespace Gate<br/>(5-Check Gate -> MLflow @production)"]
    S3 --> S4["04. Production Namespace<br/>(2 Anti-Affinity Pods • HTTPS :443)"]
    S4 --> S5["05. Continuous Monitoring<br/>(Prometheus, /monitor & Evidently)"]
    S5 -->|"Drift >= 30% -> Retrain"| S1
```

1. **Stage 1: CI Ingestion & Contract Validation (`1-ingest-clean.yml` → `make ingest-clean && make test` on `ubuntu-latest`):**
   Runs on push or PR to `main` and `feature/**`. Executes `src/data/generate.py` and `src/data/clean.py`, verifies `house_id` and `latent_exposure` are absent, checks the Pandera schema, runs the 4 stage tests via `pytest -v`, and uploads `data/processed/clean_mica.csv`.
2. **Stage 2: Model Training, MLflow `@testing` Registration & ONNX Export (`2-train-register.yml` → `make train`):**
   Triggered via `workflow_run` after Workflow 1 succeeds or `workflow_dispatch` on drift. A `select-runner` job uses the in-cluster KinD runner (`k8s/infra/github-runner.yaml`) when online and falls back to `ubuntu-latest` otherwise, logging parameters, 5-fold CV and holdout metrics, and model versions (`donegal-mica-api` aliased `@testing` with `semver`/`release`/`image` tags) to **MLflow v2** (`https://mlflow.localtest.me`, `--serve-artifacts` PVC). Passing `R2 >= 0.80` exports `artifacts/model.onnx` and `artifacts/reference_data.csv`.
3. **Stage 3: Container Build, 5-Check `testing` Gate & `production` Promotion (`3-build-deploy.yml`):**
   Runs after Workflow 2. `make docker-build-push` pushes `v1.2.<N>-g<sha7>`, `v1.2.<N>`, and `latest`; `make deploy-testing` updates `testing` (`https://mica-test.localtest.me`). `make validate-testing` runs `src/training/validate_gate.py` across 5 checks: (1) `/health` and `/health/deep` canary readiness, (2) 4 Donegal golden scenarios with monotonic risk ordering, (3) `HTTP 400` invalid-input rejection, (4) Prometheus `/metrics`, and (5) ONNX SHA-256 provenance alignment. Passing all 5 promotes MLflow `@testing` to `@production` and runs `make promote-production` (`https://mica-prod.localtest.me`).
4. **Stage 4: Continuous Observability, Drift Detection & Automated Retraining (`4-drift-retrain.yml` → `make drift-retrain`):**
   - **Runtime Observability & Canary Readiness:** `src/inference/api.py` and `src/monitoring/metrics.py` log predictions to `data/inference_logs.csv`, export request and Kolmogorov-Smirnov drift gauges to Prometheus and Grafana (`https://grafana.localtest.me`), and run an ONNX canary check on `/health/deep`.
   - **Closed-Loop Evidently Retraining:** Run weekly (`0 2 * * 1`), manually, or from `/monitor`. `src/monitoring/drift_cli.py` applies **Evidently (`DataDriftPreset`)** against `artifacts/reference_data.csv`, saves `artifacts/drift_report.html`, and calls `gh workflow run 2-train-register.yml` when `drifted_columns_share >= 0.30`.

---

## 5. References

1. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems*. Advances in Neural Information Processing Systems (NeurIPS), 28, 2503–2511.
2. Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access, 11, 31866–31879.
3. National Standards Authority of Ireland (NSAI). (2018). *I.S. 465:2018 — Assessment, testing and categorisation of damaged buildings incorporating concrete blocks containing certain deleterious materials and amendment 1:2020*.
4. Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Parkhe, P., Xie, M., Zumar, C., et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. IEEE Data Engineering Bulletin, 41(4), 39–45.
5. Bantilan, N. (2020). *Pandera: Statistical Data Validation of Pandas Dataframes*. Proceedings of the 19th Python in Science Conference (SciPy 2020), 116–124.
6. ONNX Runtime Developers. (2024). *ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator*. https://onnxruntime.ai
7. Evidently AI. (2024). *Evidently: Open-Source Machine Learning and LLM Observability Framework*. https://docs.evidentlyai.com
