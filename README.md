# Donegal Mica Structural Risk MLOps Platform

An end-to-end, reproducible MLOps platform in Python for **Donegal Defective Concrete Blocks (Mica) Structural Risk Prediction** (`mica_risk_score` `0.0`–`10.0`), engineered for the ATU MLOps Assessment Specification.

---

## 1. Architectural Overview

The platform implements all **6 core MLOps stages** — **Data Acquisition & Preprocessing**, **Model Training & Testing**, **Model Deployment**, **Continuous Integration (CI)**, **Continuous Delivery (CD)**, and **Continuous Training & Monitoring (CT/CM)** — using **CSV-backed pipeline artifacts**, **Pandera** data contracts, **stock MLflow v2** lineage & rollout-synchronized `@candidate` → `@testing` → `@production` registry tracking, a **multi-arch (`linux/amd64,linux/arm64`) Model-Baked ONNX Runtime Flask container**, **Kolmogorov-Smirnov** + **Evidently** drift monitoring, **Prometheus (`2s` pod SD)** & **Grafana Unified Alerting** auto-healing (with closed-loop live `/logs/recent` feature harvesting), **GitHub Actions**, **Docker Hub**, and **ArgoCD GitOps (`15s` reconciliation)** on a **3-node KinD Kubernetes cluster** over trusted **HTTPS (`:443`)**.

> **Architecture & Design Docs:**
>
> - Visual Guide & Runtime Cheat-Sheet: [`docs/end_to_end_mlops_architecture.md`](docs/end_to_end_mlops_architecture.md)
> - High-Level Technical Design: [`docs/high_level_technical_design.md`](docs/high_level_technical_design.md)
> - Assessment Report: [`assignment/mlops_assessment_report.md`](assignment/mlops_assessment_report.md)

![Donegal Mica MLOps Pipeline Architecture](docs/end_to_end_mlops_architecture.svg)

---

## 2. Repository Structure

```text
.
├── .github/workflows/
│   ├── 1-ingest-clean.yml       # Stage 1 CI: `make install`, `make ingest-clean`, `make test`
│   ├── 2-train-register.yml     # Stage 2 CT/CI: `make train` -> MLflow `@candidate` & ONNX export
│   └── 3-build-deploy.yml       # Stage 3 CD: multi-arch Buildx + OCI gate -> `testing` gate -> `production`
├── .env.example                 # Portable environment template (GitHub, Docker Hub, KinD, MLflow, Grafana)
├── Makefile                     # Unified entrypoint across local dev, KinD, and GitHub Actions
├── VERSION                      # Fallback semantic version Major.Minor seed (auto-detected via Git tags/overlays)
├── assignment/
│   ├── assignment-brief.md      # ATU MLOps Assessment Specification
│   └── mlops_assessment_report.md # 2-page MLOps Assessment Report
├── docs/
│   ├── end_to_end_mlops_architecture.svg # End-to-end MLOps architecture diagram
│   ├── end_to_end_mlops_architecture.md  # Visual guide & execution-zone reference
│   └── high_level_technical_design.md    # Technical design & lifecycle specification
├── scripts/
│   ├── common.sh                # Shared `.env` loader, auto SemVer (`detect_major_minor`) & MLflow helpers
│   ├── configure_env.sh         # Initializes `.env`, syncs K8s/Grafana YAMLs, secrets & GitHub rulesets
│   ├── pipeline.sh              # Pipeline executor (train, multi-arch build/verify, testing gate, drift)
│   ├── simulate_drift.py        # External 300-request coastal-surge drift client (`make simulate-drift`)
│   ├── kind_cluster.sh          # 3-Node KinD + `mkcert` HTTPS (:443) + ArgoCD (15s) + Runner manager
│   └── k8s_status.sh            # Compact 5-section K8s, HTTPS health & Docker Hub OCI status dashboard
├── k8s/
│   ├── argocd-app.yaml          # Dual ArgoCD Applications (`testing` & `production` on `gitops` branch)
│   ├── base/                    # Base Deployment (anti-affinity), ClusterIP + Headless Services & TLS Ingress
│   ├── overlays/
│   │   ├── testing/             # `testing` namespace (1 replica, `https://mica-test.localtest.me`)
│   │   └── production/          # `production` namespace (2 replicas, `https://mica-prod.localtest.me`)
│   └── infra/                   # MLflow (`--serve-artifacts`), ArgoCD Ingress, Prometheus, Grafana + Webhook Relay & Runner
├── docker/
│   └── Dockerfile               # Slim `python:3.11-slim` ONNX serving container (`requirements/serving.txt`)
├── requirements/
│   ├── serving.txt              # 5 lightweight runtime packages (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`)
│   └── pipeline.txt             # `-r serving.txt` + training, Pandera, MLflow, Evidently & pytest packages
├── src/
│   ├── common/
│   │   └── domain.py            # Shared I.S. 465 feature bounds, golden scenarios, risk tiers & `detect_major_minor()`
│   ├── data/
│   │   ├── generate.py          # Stage 1A: Donegal housing generator + headless DNS `/logs/recent` drift harvester
│   │   └── clean.py             # Stage 1B: Deduplication, median imputation, leakage drop & Pandera validation
│   ├── training/
│   │   ├── train.py             # Stage 2: 80/20 split, RandomForest, 5-fold CV, MLflow `@candidate`, ONNX export
│   │   ├── reporting.py         # MLflow diagnostic Matplotlib charts, concise run cards & governance metadata
│   │   ├── sync_mlflow.py       # Single-run MLflow provenance hydrator from Last Known Good Container
│   │   └── validate_gate.py     # Stages 3C/3D: 5-check `testing` gate (`@testing`) & headless per-pod `@production` promoter
│   ├── inference/
│   │   ├── app.py               # WSGI Application Factory (`src.inference.app:app`)
│   │   ├── api.py               # Pure JSON REST API (`/predict`, `/health`, `/health/deep`, `/logs/recent`)
│   │   ├── ui.py                # Predictor Web UI Blueprint (`GET /`)
│   │   └── templates/index.html # Predictor Web UI template
│   └── monitoring/
│       ├── metrics.py           # Prometheus counters/histograms, pure-NumPy KS drift gauges & `GET /metrics`
│       ├── provenance.py        # Lightweight `1.0s` cached stdlib `urllib` MLflow & ONNX SHA-256 tracker
│       └── drift_cli.py         # Stage 4 CLI: Standalone Evidently `DataDriftPreset` HTML report (`make drift-check`)
├── tests/
│   └── test_pipeline.py         # 4 env-driven MLOps stage tests isolated in `tmp_path`
└── kind-config.yaml             # 3-Node KinD cluster config mapping ports 80 & 443 + `.mlflow-data` hostPath
```

---

## 3. Quickstart (`Makefile`)

```bash
# 1. Initialize .env and synchronize manifests, GitHub secrets & branch rulesets
make env-init
make configure
make github-secrets
make github-rules

# 2. Run local MLOps pipeline + 4-test pytest suite + offline Evidently HTML report
make all

# 3. Provision 3-node KinD cluster, HTTPS (:443) TLS, MLflow, ArgoCD, Testing Gate & Production
make kind-up

# 4. Inspect live 5-section cluster, HTTPS canary health, ArgoCD credentials & Docker Hub OCI tags
make k8s-status
make dockerhub-status

# 5. Trigger 300 coastal-surge predictions across both production replicas to watch Grafana Auto-Heal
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
