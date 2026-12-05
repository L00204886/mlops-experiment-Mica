# MLOps Assessment Report: Donegal Mica Structural Risk Platform

**Student:** Eamon Foy | **Module:** Big Data Architecture & MLOps | **Assessment:** End-to-End MLOps Pipeline Specification (2 Pages)

---

## 1. Introduction & Details of Use Case

Concrete blocks containing excessive free muscovite mica have caused severe structural cracking across homes in County Donegal, Ireland. Under *I.S. 465:2018*, engineers assess construction era, quarry supply-chain history, Atlantic freeze-thaw exposure, and visible cracking to prioritise remediation.

This project implements a **Donegal Mica Structural Risk Prediction Platform** that predicts a continuous `mica_risk_score` (`0.0` to `10.0`) and assigns properties to three remediation tiers: `LOW` (`< 4.0`), `MODERATE` (`4.0` to `6.99`), and `HIGH` (`>= 7.0`, where `remediation_priority = True`). The codebase is organised into five single-responsibility packages under `src/{common,data,training,inference,monitoring}/`.

### Dataset Design, Live Drift Harvesting & Target Leakage Prevention
All pipeline inputs and outputs are stored as versioned CSV artifacts rather than in an external database:
- **Raw Generation & Live Log Harvesting (`src/data/generate.py` → `data/raw/mica_houses.csv`):** Generates `DATA_ROWS=500` Donegal property records (`year_built` `1970` to `2024`: low risk pre-1985, rising in the 1990s boom, peaking around 2004, and falling after 2020 aggregate controls), plus `supplier_risk` (`0` to `1`), `distance_to_risk_zone_km` (`0` to `80`), `rainfall_index` (`0` to `1`), `distance_to_coast_km` (`0` to `50`), `latent_exposure` (`0` to `1`), `crack_severity` (`0` to `10`), and target `mica_risk_score` (`0` to `10`). It injects 15 missing (`NaN`) `rainfall_index` values, 10 invalid (`-1.0`) `crack_severity` entries, and 5 duplicate `house_id` rows (505 raw rows). On drift retraining (`--ingest-live-logs`), `generate.py` queries `GET /logs/recent` across `production` pods via headless DNS to harvest up to 300 organic feature rows (with model predictions stripped to prevent self-training bias) and labels ground truth via the domain structural equation.
- **Preprocessing, Imputation & Leakage Removal (`src/data/clean.py` → `data/processed/clean_mica.csv`):** Deduplicates by `house_id`, masks out-of-range `crack_severity` (`< 0` or `> 10`) to `NaN`, and imputes missing values with column medians. Both `house_id` and `latent_exposure` are dropped before training: `latent_exposure` models laboratory core-sample mica content unavailable during an initial visual survey, so retaining it would cause target leakage. A **Pandera** `DataFrameSchema` (`strict=True`) validates the 7 remaining columns before writing `clean_mica.csv` and its SHA-256 hash.

---

## 2. MLOps Strategy Employed (Stages, Tooling & Model-Baked vs. Fetched Design)

The brief requires at least 4 pipeline stages; this platform implements all 6:
1. **Data Acquisition & Preprocessing:** Defect cleaning, live `/logs/recent` harvesting, leakage removal, Pandera validation, and SHA-256 hashing (`src/data/`).
2. **Model Training & Testing:** `src/training/train.py` uses an 80/20 split (`random_state=42`) and 5-fold cross-validation to fit a `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`), logs `RMSE`, `MAE`, and `R2` to stock **MLflow v2**, enforces `R2 >= 0.80`, stages `@candidate`, and runs `pytest` (`tests/test_pipeline.py`).
3. **Model Deployment:** A multi-arch (`linux/amd64,linux/arm64`) container (`docker/Dockerfile` with 5 packages in `requirements/serving.txt`) serves Gunicorn and Flask (`src/inference/{app,api,ui}.py`) via **Kustomize** overlays (`testing`, `production`) on a 3-node **KinD** cluster: 1 `control-plane` node terminating `mkcert` HTTPS (`:443`) via NGINX Ingress and 2 workers running anti-affinity pods reconciled every 15s by **ArgoCD**.
4. **Continuous Integration (CI):** A shared `Makefile`, `.env`, and shell scripts (`scripts/`) run identical commands locally and in GitHub Actions (`requirements/pipeline.txt`).
5. **Continuous Delivery (CD):** Semantic tags (`l00204886/donegal-mica-api:v1.2.<N>-g<sha7>`, `v1.2.<N>`, `latest`) push to Docker Hub with OCI platform verification, pass 5 live checks in `testing` (`validate_gate.py`) to set `@testing`, and flip `@production` once headless DNS confirms every `production` pod serves the new tag.
6. **Continuous Training & Monitoring (CT/CM):** Zero-credential serving pods log organic requests to `data/inference_logs.csv`, expose **Prometheus** Kolmogorov-Smirnov drift and `1.0s`-cached MLflow provenance gauges (`src/monitoring/{metrics,provenance}.py`), and trigger **Grafana Unified Alerting** (`MicaDataDriftAutoHeal`) via an `mlops-infra` webhook relay, alongside batch **Evidently** reporting (`drift_cli.py`).

### Architectural Decision: Model-Baked ONNX Container vs. Model-Fetched Pattern
A central deployment choice is whether pods fetch model weights at startup from remote storage (such as S3 or MinIO) or bake the validated model into the image during CI/CD:

| Dimension | Model-Baked ONNX Pattern (Chosen Strategy) | Model-Fetched Pattern (Runtime S3/MLflow Pull) |
| :--- | :--- | :--- |
| **Pod Startup & Resilience** | Loads `model.onnx` locally from the image with no startup downloads or storage credentials in serving pods. | Startup and scaling depend on artifact-store availability and runtime credentials. |
| **Inference Runtime** | **ONNX** Runtime runs the compiled graph using 5 serving packages (`requirements/serving.txt`), omitting `scikit-learn`, `mlflow`, and `evidently`. | Typically bundles matching `scikit-learn` and `pickle` libraries in the serving image. |
| **Rollbacks & GitOps Audit** | Couples each `v1.2.<N>-g<sha7>` tag to one Git SHA, code revision, and SHA-256 verified `model.onnx`, reverting code and model together. | Code and fetched model versions can desynchronise unless pinned externally. |

We therefore pair MLflow lineage (`@candidate` → `@testing` → `@production`) with a model-baked image: `skl2onnx` compiles passing models to `artifacts/model.onnx`, copied with `artifacts/reference_data.csv` into `docker/Dockerfile`.

---

## 3. Branching Strategy (Trunk-Based `main` + Dedicated `gitops` State Branch)

GitHub repository rulesets (`make github-rules`) separate human code commits from automated Kubernetes state across three tiers:
- **Short-Lived PR Branches (`feat/*`, `fix/*`):** Pull Requests to `main` run **Workflow 1 (`1-ingest-clean.yml`)**, gating merges on Pandera validation and `tests/test_pipeline.py`.
- **`main` Branch (Code Trunk):** Protected against direct pushes (`paths-ignore` skips docs-only edits). Merged PRs chain **Workflow 1 → Workflow 2 → Workflow 3**.
- **`gitops` Branch (ArgoCD State):** Watched by **ArgoCD** (`targetRevision: gitops`). Stage 3 commits `k8s/overlays/testing/kustomization.yaml` (`v1.2.<N>-g<sha7>`) via an ephemeral `git worktree` and updates `overlays/production` only after all 5 `testing` checks pass, keeping `main` free of bot commits.

---

## 4. Detailed Workflows for CI/CD and CT/CM

Three GitHub Actions workflows in `.github/workflows/` pair with in-cluster Grafana Unified Alerting to automate the lifecycle (see [`docs/end_to_end_mlops_architecture.svg`](../docs/end_to_end_mlops_architecture.svg)):

![Donegal Mica MLOps Pipeline Architecture](../docs/end_to_end_mlops_architecture.svg)

```mermaid
flowchart LR
    S1["01. Data & Live Harvest<br/>(Pandera & Leakage Drop)"] --> S2["02. Hybrid Training<br/>(MLflow @candidate & ONNX)"]
    S2 --> S3["03. Multi-Arch & Testing Gate<br/>(5 Checks -> MLflow @testing)"]
    S3 --> S4["04. Production Namespace<br/>(2 HA Pods -> @production)"]
    S4 --> S5["05. KS Drift & Grafana Alert<br/>(2s Prometheus & Relay :9095)"]
    S5 -->|"Drift >= 30% -> Harvest /logs/recent"| S1
```

1. **Stage 1: CI Ingestion & Contract Validation (`1-ingest-clean.yml` → `make ingest-clean && make test`):**
   Runs on `main` pushes and Pull Requests (`ubuntu-latest`), executing `generate.py`, `clean.py`, Pandera checks, and all 4 `pytest` tests before uploading `clean_mica.csv`.
2. **Stage 2: Hybrid Training & ONNX Export (`2-train-register.yml` → `make train`):**
   Runs after Workflow 1 or on drift dispatch under the shared `mlops-release-pipeline` lock. `select-runner` routes to the KinD runner (`k8s/infra/github-runner.yaml`) when online or `ubuntu-latest` otherwise, logging metrics, `ingestion_source`, and `@candidate` versions to **MLflow v2** (`https://mlflow.localtest.me`) and exporting `model.onnx` and `reference_data.csv`.
3. **Stage 3: Multi-Arch Build, `testing` Gate & `production` Promotion (`3-build-deploy.yml`):**
   `make docker-build-push` builds multi-arch `v1.2.<N>-g<sha7>` images and verifies `amd64`/`arm64` OCI manifests before `make deploy-testing` updates `origin/gitops`. `make validate-testing` sets `@testing` and checks: (1) `/health` and `/health/deep` canary readiness, (2) 4 Donegal golden scenarios with monotonic risk ordering, (3) `HTTP 400` invalid-input rejection, (4) Prometheus `/metrics`, and (5) ONNX SHA-256 alignment. Passing runs `make promote-production`, verifying all `production` pod IPs via headless DNS before setting `@production`.
4. **Stage 4: Observability, Drift Detection & Closed-Loop Auto-Healing (`k8s/infra/monitoring.yaml`):**
   - **KS Telemetry & Grafana Webhook:** Prometheus scrapes pods every `2s` (`metrics.py` requires `>= 100` samples in a `300`-sample window, `p < 0.05`, `D >= 0.25`). When `make simulate-drift` sends 300 coastal-surge requests (`drift_share >= 0.30`), Grafana's `MicaDataDriftAutoHeal` rule (`10s` eval) calls the `github-dispatch-relay` sidecar (`300s` cooldown) to dispatch `2-train-register.yml`, harvest `/logs/recent`, and roll out a fresh baseline.
   - **Batch Evidently Report (`make drift-check`):** `drift_cli.py` runs **Evidently (`DataDriftPreset`)** to save `artifacts/drift_report.html`.

---

## 5. References

1. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems*. Advances in Neural Information Processing Systems (NeurIPS), 28, 2503–2511.
2. Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access, 11, 31866–31879.
3. National Standards Authority of Ireland (NSAI). (2018). *I.S. 465:2018 — Assessment, testing and categorisation of damaged buildings incorporating concrete blocks containing certain deleterious materials and amendment 1:2020*.
4. Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Parkhe, P., Xie, M., Zumar, C., et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. IEEE Data Engineering Bulletin, 41(4), 39–45.
5. Bantilan, N. (2020). *Pandera: Statistical Data Validation of Pandas Dataframes*. Proceedings of the 19th Python in Science Conference (SciPy 2020), 116–124.
6. ONNX Runtime Developers. (2024). *ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator*. https://onnxruntime.ai
7. Evidently AI. (2024). *Evidently: Open-Source Machine Learning and LLM Observability Framework*. https://docs.evidentlyai.com
