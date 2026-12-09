# Donegal Mica Structural Risk MLOps Platform

This repository implements an automated Python MLOps platform that predicts structural deterioration risk in County Donegal concrete blockwork dwellings (`mica_risk_score`, from `0.0` to `10.0`). Scoring aligns with the assessment criteria of Irish Standard I.S. 465:2018 (National Standards Authority of Ireland, 2018), grouping properties into `LOW` (`< 4.0`), `MODERATE` (`4.0-6.99`), and `HIGH` (`>= 7.0`, `remediation_priority=True`) remediation tiers.

---

## 1. Architectural Overview

The platform connects six MLOps lifecycle stages across local development and GitHub Actions through a shared `Makefile` and `.env` configuration (Kreuzberger et al., 2023):

1. **Data Acquisition and Validation:** Generates `500` synthetic Donegal dwelling records (`year_built` `1970-2024`) with injected missing, negative, and duplicate defects (`505` raw rows), cleans and deduplicates rows, drops `house_id` and `latent_exposure` to prevent target leakage, and enforces strict column contracts with Pandera (Bantilan, 2020).
2. **Model Training and Registration:** Fits a scikit-learn `RandomForestRegressor` (`200` trees, `max_depth=12`, `min_samples_leaf=2`, `random_state=42`) on an `80/20` split with 5-fold cross-validation. Candidates must pass `R² >= 0.80` before compilation to ONNX (`opset=15`, parity `< 1e-4` against ONNX Runtime) and staged registration (`@candidate`, `@testing`, `@production`) in MLflow (Zaharia et al., 2018; ONNX Runtime Developers, 2024).
3. **Model-Baked Container Packaging:** Builds multi-architecture (`linux/amd64`, `linux/arm64`) OCI images (`docker/Dockerfile`, `python:3.11-slim`) that install five serving dependencies (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`) and bake `/app/artifacts/{model.onnx, reference_data.csv, model_metadata.json}` directly into the image so serving pods run without registry credentials (Docker Inc., 2024; Pallets Projects, 2024).
4. **Continuous Integration (CI):** Runs Pandera validation and an 8-test `pytest` suite (`tests/test_pipeline.py` and `tests/test_relay.py`) on pull requests and code pushes to `main`, plus dedicated component CI/CD for the standalone webhook relay (`4-relay-release.yml`) (GitHub Inc., 2024).
5. **GitOps Continuous Delivery (CD):** Updates Kustomize overlays on an isolated `gitops` branch via detached `git worktree` commits so manifest updates never re-trigger `main` builds. Three ArgoCD `Applications` (`donegal-mica-testing`, `donegal-mica-production`, `donegal-mica-relay`) reconcile a 3-node KinD Kubernetes cluster every `15s`, promoting `@production` only after five live HTTP and metric checks pass in `testing` and all headless replica IPs roll out (Kubernetes Authors, 2024).
6. **Continuous Monitoring and Retraining (CT/CM):** Prometheus scrapes `/metrics` every `2s` while the API runs a two-sample Kolmogorov-Smirnov drift test (`>= 100` predictions in a `300`-row/`30`-day window, `p < 0.05`, `D >= 0.25`, drifted feature share `>= 0.30`). When `MicaDataDriftAutoHeal` fires (`10s` evaluation, `10s` pending), Grafana calls `github-dispatch-relay` (`mlops-infra:9095/webhook`, `300s` cooldown) to trigger Workflow 2 with live `/logs/recent` feature harvesting. Offline HTML drift diagnostics run via Evidently `DataDriftPreset` (`make drift-check`) (Evidently AI, 2024).

Current architectural trade-offs and production hardening paths are documented in [IMPROVEMENTS.md](IMPROVEMENTS.md).

```mermaid
flowchart LR
    subgraph GHA["GitHub Actions (Makefile Parity)"]
        WF1["1-ingest-clean.yml (CI + Pandera + 8 Tests)"]
        WF2["2-train-register.yml (CT + ONNX + @candidate)"]
        WF3["3-build-deploy.yml (Multi-Arch Build + Gate)"]
        WF4["4-relay-release.yml (Relay CI/CD)"]
        WF1 --> WF2 --> WF3
    end

    DH["Docker Hub (linux/amd64, linux/arm64)"]
    GO["gitops Branch (Kustomize Overlays)"]

    subgraph KIND["3-Node KinD Cluster (HTTPS :443 via NGINX + mkcert)"]
        ARGO["ArgoCD (15s Sync: testing, production, relay)"]
        TEST["testing Namespace (1 Pod, 5-Check Gate -> @testing)"]
        PROD["production Namespace (2 Anti-Affinity Pods -> @production)"]
        MLF["MLflow v2 Registry (.mlflow-data)"]
        PROM["Prometheus (2s Scrape + KS Drift) & Grafana Alerting"]
        REL["github-dispatch-relay (:9095/webhook, 300s Cooldown)"]
        RUN["Self-Healing KinD Runner (token-refresher Sidecar)"]
    end

    WF2 <--> MLF
    WF3 --> DH
    WF4 --> DH
    WF3 --> GO
    WF4 --> GO
    GO --> ARGO
    DH --> TEST
    DH --> PROD
    ARGO --> TEST
    ARGO --> PROD
    ARGO --> REL
    WF3 --> TEST
    WF3 --> MLF
    PROD --> PROM --> REL -->|"workflow_dispatch (--ingest-live-logs)"| WF2
    PROD -.->|"GET /logs/recent"| WF2
    RUN -.->|"Hybrid runs-on (ubuntu-latest fallback)"| WF2
    RUN -.->|"Hybrid runs-on (ubuntu-latest fallback)"| WF3
```

---

## 2. Repository Structure

```text
.
├── .github/workflows/
│   ├── 1-ingest-clean.yml       # Stage 1 CI: `make install`, `make ingest-clean`, `make test` (8 tests)
│   ├── 2-train-register.yml     # Stage 2 CT: hybrid runner routing, `make train` -> MLflow `@candidate` & ONNX
│   ├── 3-build-deploy.yml       # Stage 3 CD: multi-arch Buildx + OCI check -> `testing` gate -> `production`
│   └── 4-relay-release.yml      # Relay CI/CD: `make test-relay` -> multi-arch relay image -> `k8s/relay` GitOps
├── .dockerignore                # Excludes training data, secrets, and git history from container contexts
├── .env.example                 # Portable environment template (GitHub, Docker Hub, KinD, MLflow, Grafana)
├── IMPROVEMENTS.md              # Current architectural trade-offs and production upgrade roadmap
├── Makefile                     # Unified CLI entrypoint across local laptops, KinD, and GitHub Actions
├── RELAY_VERSION                # Semantic version source (`X.Y.Z`) for `donegal-mica-relay`
├── VERSION                      # Fallback `Major.Minor` seed (auto-detected via Git tags/overlays)
├── kind-config.yaml             # 3-node KinD topology mapping ports 80 & 443 + `.mlflow-data` hostPath
├── artifacts/
│   ├── model.onnx               # Exported RandomForest ONNX graph (`opset=15`, parity `< 1e-4`)
│   └── reference_data.csv       # Baseline training feature distribution baked for KS & Evidently drift checks
├── data/
│   ├── raw/mica_houses.csv      # Raw Donegal dwelling dataset (505 rows with seeded quality defects)
│   └── processed/clean_mica.csv # Deduplicated, imputed, leakage-free 500-row Pandera-validated dataset
├── docker/
│   ├── Dockerfile               # Slim `python:3.11-slim` ONNX serving image (`requirements/serving.txt`)
│   └── Dockerfile.relay         # Standalone stdlib-only webhook relay image (`src/monitoring/relay.py`)
├── k8s/
│   ├── argocd-app.yaml          # Three ArgoCD Applications (`testing`, `production`, `relay` on `gitops`)
│   ├── base/                    # Base API Deployment (`podAntiAffinity`), ClusterIP + Headless Services & Ingress
│   ├── overlays/
│   │   ├── testing/             # `testing` namespace (1 replica, `https://mica-test.localtest.me`)
│   │   └── production/          # `production` namespace (2 replicas, `https://mica-prod.localtest.me`)
│   ├── relay/                   # Standalone `github-dispatch-relay` Deployment, Service & Kustomization
│   └── infra/                   # MLflow (`--serve-artifacts`), ArgoCD Ingress, Prometheus/Grafana & self-healing Runner
├── requirements/
│   ├── serving.txt              # 5 runtime packages (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`)
│   └── pipeline.txt             # `-r serving.txt` + scikit-learn, skl2onnx, Pandera, MLflow, Evidently & pytest
├── scripts/
│   ├── common.sh                # Shared `.env` loader, SemVer resolution (`detect_major_minor`) & MLflow helpers
│   ├── configure_env.sh         # Initializes `.env` and syncs K8s, Kustomize, Grafana, secrets & rulesets
│   ├── pipeline.sh              # Unified CI/CD stage executor invoked by `Makefile` targets
│   ├── simulate_drift.py        # Sends 300 coastal-surge `POST /predict` requests (`make simulate-drift`)
│   ├── kind_cluster.sh          # 3-node KinD + `mkcert` TLS (:443) + ArgoCD (15s) + self-healing Runner manager
│   └── k8s_status.sh            # 5-section cluster, HTTPS canary health, ArgoCD & Docker Hub OCI dashboard
├── src/
│   ├── common/domain.py         # Shared I.S. 465 feature bounds, golden scenarios, risk tiers & SemVer helper
│   ├── data/
│   │   ├── generate.py          # Stage 1A: Donegal dwelling generator + headless DNS `/logs/recent` harvester
│   │   └── clean.py             # Stage 1B: Deduplication, median imputation, leakage removal & Pandera check
│   ├── training/
│   │   ├── train.py             # Stage 2: 80/20 split, RandomForest, 5-fold CV, MLflow `@candidate` & ONNX export
│   │   ├── reporting.py         # MLflow diagnostic Matplotlib plots, run summary cards & governance tags
│   │   ├── sync_mlflow.py       # Single-run MLflow provenance hydrator from Last Known Good Container
│   │   └── validate_gate.py     # Stages 3C/3D: 5-check `testing` gate (`@testing`) & per-pod `@production` promoter
│   ├── inference/
│   │   ├── app.py               # Flask WSGI application factory (`src.inference.app:app`)
│   │   ├── api.py               # JSON REST API (`/predict`, `/health`, `/health/deep`, `/logs/recent`)
│   │   ├── ui.py                # Browser predictor UI blueprint (`GET /`)
│   │   └── templates/index.html # Predictor web interface template
│   └── monitoring/
│       ├── metrics.py           # Prometheus metrics, pure-NumPy two-sample KS drift gauges & `GET /metrics`
│       ├── provenance.py        # `1.0s`-cached stdlib `urllib` MLflow alias & ONNX SHA-256 verifier
│       ├── relay.py             # Parameterized stdlib-only Grafana-to-GitHub `workflow_dispatch` relay (`:9095`)
│       └── drift_cli.py         # Stage 4 CLI: offline Evidently `DataDriftPreset` HTML report (`make drift-check`)
└── tests/
    ├── test_pipeline.py         # 4 end-to-end data, ONNX training, Flask API, and KS drift unit tests
    └── test_relay.py            # 4 standalone stdlib-only, cooldown, state-encoding & env-config relay tests
```

---

## 3. Quickstart (`Makefile`)

```bash
# 1. Initialize .env and sync K8s manifests, GitHub Actions secrets & branch rulesets
make env-init
make configure
make github-secrets
make github-rules

# 2. Replicate CI locally (Pandera ingestion/cleaning + all 8 pytest unit & contract tests)
make ci

# 3. Run full local MLOps pipeline + tests + gate + offline Evidently HTML drift report
make all

# 4. Provision 3-node KinD cluster, mkcert HTTPS (:443), MLflow, ArgoCD, Self-Healing Runner & APIs
make kind-up

# 5. Replicate CD or standalone Relay CI/CD locally (set COMMIT_AND_PUSH=false for local dry-runs)
COMMIT_AND_PUSH=false make cd
COMMIT_AND_PUSH=false make relay-release

# 6. Inspect live 5-section cluster health, ArgoCD sync, TLS endpoints & Docker Hub OCI tags
make k8s-status
make dockerhub-status

# 7. Send 300 coastal-surge predictions across production replicas to trigger Grafana Auto-Heal
make simulate-drift
```

### Live HTTPS (`:443`) Endpoints

| Service | Namespace | URL |
| :--- | :--- | :--- |
| **Donegal Mica Testing Gate (`@testing`)** | `testing` | `https://mica-test.localtest.me` |
| **Donegal Mica Production App (`@production`)** | `production` | `https://mica-prod.localtest.me` |
| **Grafana MLOps Command Center & Alerting** | `mlops-infra` | `https://grafana.localtest.me` |
| **MLflow Tracking & Model Registry** | `mlops-infra` | `https://mlflow.localtest.me` |
| **ArgoCD GitOps UI (`15s` Reconciliation)** | `argocd` | `https://argocd.localtest.me` |
| **Prometheus Metrics & Pod Service Discovery** | `mlops-infra` | `https://prometheus.localtest.me` |

---

## 4. Standards and References

Bantilan, N. (2020) 'pandera: Statistical data validation of pandas DataFrames', *Proceedings of the 19th Python in Science Conference (SciPy 2020)*, pp. 116-124. doi:10.25080/Majora-342d178e-021.

Docker Inc. (2024) *Multi-platform builds*. Available at: https://docs.docker.com/build/building/multi-platform/ (Accessed: 9 December 2026).

Evidently AI (2024) *Evidently documentation*. Available at: https://docs.evidentlyai.com (Accessed: 9 December 2026).

GitHub Inc. (2024) *GitHub Actions documentation*. Available at: https://docs.github.com/en/actions (Accessed: 9 December 2026).

Kreuzberger, D., Kühl, N. and Hirschl, S. (2023) 'Machine Learning Operations (MLOps): Overview, definition, and architecture', *IEEE Access*, 11, pp. 31866-31879. doi:10.1109/ACCESS.2023.3262138.

Kubernetes Authors (2024) *Kubernetes documentation*. Available at: https://kubernetes.io/docs/home/ (Accessed: 9 December 2026).

National Standards Authority of Ireland (2018) *I.S. 465:2018: Assessment, testing and categorisation of damaged buildings incorporating concrete blocks containing certain deleterious materials*. Dublin: NSAI.

ONNX Runtime Developers (2024) *ONNX Runtime*. Available at: https://onnxruntime.ai (Accessed: 9 December 2026).

Pallets Projects (2024) *Flask documentation*. Available at: https://flask.palletsprojects.com/ (Accessed: 9 December 2026).

Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S.A., Konwinski, A., Murching, S., Nykodym, T., Ogilvie, P., Parkhe, M., Rao, S. and Zumar, C. (2018) 'Accelerating the machine learning lifecycle with MLflow', *IEEE Data Engineering Bulletin*, 41(4), pp. 39-45.
