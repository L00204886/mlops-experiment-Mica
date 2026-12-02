# Donegal Mica Structural Risk MLOps Platform

An end-to-end, reproducible MLOps platform in Python for **Donegal Defective Concrete Blocks (Mica) Structural Risk Prediction** (`mica_risk_score` `0.0`–`10.0`), engineered for the ATU MLOps Assessment Specification.

---

## 1. Architectural Overview

The platform implements all **6 core MLOps stages** — **Data Acquisition & Preprocessing**, **Model Training & Testing**, **Model Deployment**, **Continuous Integration (CI)**, **Continuous Delivery (CD)**, and **Continuous Training & Monitoring (CT/CM)** — using **CSV-backed immutable pipeline artifacts**, **Pandera** data contracts, **stock MLflow v2** lineage & `@testing` → `@production` registry tracking, a **slim Model-Baked ONNX Runtime Flask container**, **Evidently** + **Kolmogorov-Smirnov** drift monitoring, **Prometheus** & **Grafana** observability, **GitHub Actions**, **Docker Hub**, and **ArgoCD GitOps** on a **3-node KinD Kubernetes cluster** over trusted **HTTPS (`:443`)**.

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
│   ├── 2-train-register.yml     # Stage 2 CT/CI: `make train` -> MLflow `@testing` & ONNX export
│   ├── 3-build-deploy.yml       # Stage 3 CD: `make docker-build-push` -> testing gate -> production
│   └── 4-drift-retrain.yml      # Stage 4 CM/CT: `make drift-retrain` -> dispatches Stage 2 on drift
├── .env.example                 # Portable environment template (GitHub, Docker Hub, KinD, MLflow)
├── Makefile                     # Unified entrypoint across local dev, KinD, and GitHub Actions
├── VERSION                      # Semantic version Major.Minor track (`1.2.0` -> `v1.2.<MLFLOW_VER>`)
├── assignment/
│   ├── assignment-brief.md      # ATU MLOps Assessment Specification
│   └── mlops_assessment_report.md # 2-page MLOps Assessment Report
├── docs/
│   ├── end_to_end_mlops_architecture.svg # End-to-end MLOps architecture diagram
│   ├── end_to_end_mlops_architecture.md  # Visual guide & execution-zone reference
│   └── high_level_technical_design.md    # Technical design & lifecycle specification
├── scripts/
│   ├── common.sh                # Shared `.env` loader, Python/MLflow/SemVer & TLS helpers
│   ├── configure_env.sh         # Initializes `.env`, syncs K8s YAMLs & GitHub Actions secrets
│   ├── pipeline.sh              # Pipeline executor (train, docker-build-push, testing gate, drift)
│   ├── kind_cluster.sh          # 3-Node KinD + `mkcert` HTTPS (:443) + ArgoCD + Runner manager
│   └── k8s_status.sh            # Compact 5-section K8s, HTTPS health & Docker Hub status dashboard
├── k8s/
│   ├── argocd-app.yaml          # Dual ArgoCD Applications (`testing` & `production` namespaces)
│   ├── base/                    # Base Deployment (anti-affinity), ClusterIP Service & TLS Ingress
│   ├── overlays/
│   │   ├── testing/             # `testing` namespace (1 replica, `https://mica-test.localtest.me`)
│   │   └── production/          # `production` namespace (2 replicas, `https://mica-prod.localtest.me`)
│   └── infra/                   # MLflow (`--serve-artifacts`), ArgoCD Ingress, Prometheus, Grafana & Runner
├── docker/
│   └── Dockerfile               # Slim `python:3.11-slim` ONNX serving container (`requirements/serving.txt`)
├── requirements/
│   ├── serving.txt              # 5 lightweight runtime packages (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`)
│   └── pipeline.txt             # `-r serving.txt` + training, Pandera, MLflow, Evidently & pytest packages
├── src/
│   ├── common/
│   │   └── domain.py            # Shared Donegal Mica feature bounds, golden scenarios & risk tiers
│   ├── data/
│   │   ├── generate.py          # Stage 1A: Synthetic Donegal Mica dataset generator with defect injection
│   │   └── clean.py             # Stage 1B: Deduplication, median imputation, leakage drop & Pandera validation
│   ├── training/
│   │   ├── train.py             # Stage 2: 80/20 split, RandomForest, 5-fold CV, MLflow `@testing`, ONNX export
│   │   ├── reporting.py         # MLflow diagnostic Matplotlib charts, run summary card & governance docs
│   │   └── validate_gate.py     # Stage 3C: 5-check `testing` namespace gate & MLflow `@production` promoter
│   ├── inference/
│   │   ├── app.py               # WSGI Application Factory (`src.inference.app:app`)
│   │   ├── api.py               # Pure JSON REST Inference & Health API (`/predict`, `/health`, `/health/deep`)
│   │   ├── ui.py                # Predictor Web UI Blueprint (`GET /`)
│   │   └── templates/index.html # Predictor Web UI template
│   └── monitoring/
│       ├── metrics.py           # Prometheus telemetry counters/gauges, NumPy KS drift math & `GET /metrics`
│       ├── simulator.py         # Drift Simulator & Retraining Control Center Blueprint (`/monitor`, `/api/monitor/*`)
│       ├── retrain_ops.py       # MLflow/GitHub REST clients, HTML drift report renderer & `RetrainCoordinator`
│       ├── drift_cli.py         # Stage 4 CLI: Evidently `DataDriftPreset` batch drift monitor
│       └── templates/monitor.html # Drift & Retrain Simulator UI template
├── tests/
│   └── test_pipeline.py         # 4 env-driven MLOps stage tests isolated in `tmp_path`
└── kind-config.yaml             # 3-Node KinD cluster config mapping ports 80 & 443 on control-plane
```

---

## 3. Quickstart (`Makefile`)

```bash
# 1. Initialize .env and synchronize manifests / GitHub secrets
make env-init
make configure
make github-secrets

# 2. Run local MLOps pipeline + 4-test pytest suite
make all

# 3. Provision 3-node KinD cluster, HTTPS (:443) TLS, MLflow, ArgoCD, Testing Gate & Production
make kind-up

# 4. Inspect live 5-section cluster, HTTPS canary health, ArgoCD credentials & Docker Hub tags
make k8s-status

# 5. Build & push semantic version tags (v1.2.N-gSHA, v1.2.N, latest) to Docker Hub
make docker-build-push
make dockerhub-status
```

### Live HTTPS (`:443`) Endpoints

| Service                                     | Namespace       | URL                                        |
| :------------------------------------------ | :-------------- | :----------------------------------------- |
| **Donegal Mica Testing Gate**         | `testing`     | `https://mica-test.localtest.me`         |
| **Donegal Mica Production App**       | `production`  | `https://mica-prod.localtest.me`         |
| **Drift & Retraining Control Center** | `production`  | `https://mica-prod.localtest.me/monitor` |
| **ArgoCD GitOps UI**                  | `argocd`      | `https://argocd.localtest.me`            |
| **MLflow Tracking & Registry**        | `mlops-infra` | `https://mlflow.localtest.me`            |
| **Grafana MLOps Dashboard**           | `mlops-infra` | `https://grafana.localtest.me`           |
| **Prometheus Metrics & Alerts**       | `mlops-infra` | `https://prometheus.localtest.me`        |
