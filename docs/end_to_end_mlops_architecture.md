# Donegal Mica MLOps Platform Architecture — Visual Guide & Runtime Locations

This document presents the end-to-end architecture diagram for the **Donegal Mica Structural Risk MLOps Platform**, highlighting:
1. **Portable `.env` Configuration (`make configure`, `make github-secrets` & `make github-rules`)** driving GitHub, Docker Hub, Kustomize, KinD, MLflow, Prometheus, and Grafana settings from a single file.
2. **Modular Single-Responsibility Codebase:** Dedicated `src/{common,data,training,inference,monitoring}/` packages, zero-credential slim serving pods (`docker/Dockerfile` + `requirements/serving.txt`), and isolated `mlops-infra` webhook auto-healing.
3. **Execution Boundaries:** **Zone 1 (GitHub Actions Cloud & Multi-Arch Docker Hub OCI Registry)** vs. **Zone 2 (Local 3-Node KinD Kubernetes Cluster over `mkcert` HTTPS `:443`)**.
4. **Rollout-Synchronized MLflow Registry Promotion (`@candidate` → `@testing` → `@production`):** New models stage under **`@candidate`** during multi-arch image builds, flip atomically to **`@testing`** once ArgoCD rolls out `k8s/overlays/testing` and pass **`validate_gate.py` (5 Checks)**, and flip to **`@production`** only after headless DNS confirms every `production` replica is serving the promoted tag.

![Donegal Mica MLOps Platform Architecture](end_to_end_mlops_architecture.svg)

---

## 1. Where Everything Runs (Presentation Cheat-Sheet)

| Component / Stage | Where It Runs (Execution Location) | Role in the Pipeline |
| :--- | :--- | :--- |
| **`.env` & `scripts/{common,configure_env}.sh`** | **Local Dev & GitHub Actions Secrets/Variables** *(`make env-init`, `make configure`, `make github-secrets`, `make github-rules`)* | Centralizes repo/registry IDs, `*.localtest.me` HTTPS hosts, quality/drift gates, `2s` scrape/refresh intervals, `10s` alert cadence, and GitHub branch protection rulesets (`main` PR-gated, `gitops` automated). |
| **Raw Data, Live Log Harvest & Pandera Cleaning (`src/data/{generate,clean}.py`)** | **Zone 1 (`ubuntu-latest` on WF1) & Zone 2 (KinD Runner on Drift WF2)** *(via `make ingest-clean` & `make test`)* | Generates `DATA_ROWS=500` Donegal houses (+ injected defects); on drift retrain (`--ingest-live-logs`), harvests up to `300` real organic rows across `production` pods (`GET /logs/recent`, `y_hat` stripped) labeled via the I.S. 465 oracle, **drops `house_id` & `latent_exposure`**, and validates Pandera. |
| **CSV Data Store (`clean_mica.csv` & `reference_data.csv`)** | **Zone 1 & Zone 2: GitHub Artifacts & Baked Container** | Stores the Pandera-validated training rows (`SHA-256` hashed) and the `X_train` feature baseline (`reference_data.csv`) baked into serving containers for live KS drift comparison. |
| **Training Pipeline (`src/training/train.py`)** | **Zone 2: KinD Cluster (`mlops-infra` Self-Hosted Runner Pod)** *(Workflow 2: `2-train-register.yml` via `make train`, with Cloud fallback)* | Trains `RandomForestRegressor` (80/20 split + 5-Fold CV), enforces **`R² >= 0.80`**, logs `ingestion_source` & `live_rows_ingested`, compiles `artifacts/model.onnx` (`opset=15`), and stages the version in MLflow as **`@candidate`** with SemVer tags. |
| **Stock MLflow v2 Server (`mlflow-tracking:5000`)** | **Zone 2: KinD Cluster (`namespace: mlops-infra`)** *(Exposed at `https://mlflow.localtest.me`)* | Stock MLflow v2 server (`--serve-artifacts` persisted via `./.mlflow-data` hostPath) storing experiment runs, dataset lineage, diagnostic plots, and managing **`@candidate` → `@testing` → `@production`** aliases. |
| **Multi-Arch Slim Image (`docker/Dockerfile`) & Dual Overlays** | **Zone 1: GitHub Actions Cloud & Docker Hub** *(Workflow 3: `3-build-deploy.yml` via `make docker-build-push`)* | Builds `linux/amd64,linux/arm64` via `BUILDX_BUILDER` with `:buildcache` (`5` packages in `requirements/serving.txt`), verifies both architectures exist in the remote Docker Hub OCI manifest (`verify-manifest`), and updates `origin/gitops`. |
| **ArgoCD GitOps Controller (`15s` Poll)** | **Zone 2: KinD Cluster (`namespace: argocd`)** *(Exposed at `https://argocd.localtest.me`)* | Reconciles `donegal-mica-testing` (`k8s/overlays/testing`) and `donegal-mica-production` (`k8s/overlays/production`) from `origin/gitops` every `15s` with `prune: true` and `selfHeal: true`. |
| **Testing Gate & Per-Replica Promoter (`src/training/validate_gate.py`)** | **Zone 2: KinD Cluster (`testing` -> `production`)** *(`make validate-testing` & `make promote-production`)* | Stage 3C waits for `testing` rollout, flips **`@testing`**, and runs **5 checks** (canary `/health/deep`, 4 Donegal golden scenarios, HTTP 400 negative contract, `/metrics`, ONNX SHA-256). Stage 3D verifies every `production` pod IP via headless DNS before flipping **`@production`**. |
| **Production Serving (`src/inference/{app,api,ui}.py` & `provenance.py`)** | **Zone 2: KinD Cluster (`namespace: production`, 2 Pods on `worker` & `worker2`)** *(Exposed at `https://mica-prod.localtest.me`)* | Runs 2 anti-affinity Gunicorn (`--workers 1 --threads 4`) + ONNX Runtime replicas with **zero CI credentials**, serving `GET /`, `POST /predict`, `GET /health/deep`, `GET /logs/recent` (`y_hat` stripped), and `GET /metrics`. |
| **Client UI, Drift Client & NGINX HTTPS Ingress (`:443`)** | **Zone 2: KinD Cluster (`control-plane` node, `namespace: ingress-nginx`)** *(plus external `make simulate-drift`)* | Terminates trusted `mkcert` TLS (`secret/localtest-tls`) across 6 `*.localtest.me` hosts with cookie-free round-robin so `scripts/simulate_drift.py` (`Connection: close`) splits 300 coastal-surge requests 50/50 across both `production` pods. |
| **Prometheus, Grafana Alerting & Auto-Heal Relay (`k8s/infra/monitoring.yaml`)** | **Zone 2: KinD Cluster (`namespace: mlops-infra`)** *(Exposed at `https://grafana.localtest.me` & `prometheus.localtest.me`)* | Prometheus scrapes `Running + Ready` pods every `2s`; Grafana's `MicaDataDriftAutoHeal` rule (`10s` eval, `for: 10s`, `> 0.299`) fires into the `github-dispatch-relay` sidecar (`:9095`, `300s` cooldown lock), dispatching **Workflow 2** and exporting live `WF1/WF2/WF3` tiles. |

---

## 2. Companion Mermaid Diagram (Execution Zones & Closed-Loop Drift Auto-Healing)

```mermaid
flowchart LR
    subgraph Z1["Zone 1: GitHub Actions Cloud (ubuntu-latest), .env Config & Multi-Arch Docker Hub"]
        ENV[".env Config<br/>(make configure)"] --> RAW["Stage 1A Generator<br/>(generate.py + /logs/recent)"]
        RAW --> PANDERA["Stage 1B Pandera Clean<br/>(clean.py • Drop Leakage)"]
        PANDERA --> CSV["CSV Data Store<br/>(clean_mica.csv & reference_data.csv)"]
        DHUB["Docker Hub OCI (amd64/arm64)<br/>(Dockerfile • v1.2.N-gSHA)"] --> KUST["gitops Branch Overlays<br/>(1. testing -> 2. production)"]
    end

    subgraph Z2["Zone 2: Local 3-Node KinD Kubernetes Cluster (HTTPS :443)"]
        TRAIN["Training Pipeline (WF2)<br/>(train.py • R² >= 0.80)"] -->|"Stages @candidate"| MLFLOW["Stock MLflow v2 Registry<br/>(@candidate -> @testing -> @production)"]
        ARGO["ArgoCD GitOps (15s)<br/>(https://argocd.localtest.me)"] --> TEST_NS["Testing Namespace (1 Pod)<br/>(5-Check Gate -> @testing)"]
        TEST_NS ==>|"PASS: Stage 3D Headless Sync"| PROD_NS["Production Namespace (2 Pods)<br/>(Workers 1 & 2 -> @production)"]
        PROD_NS -->|"Aligns @production"| MLFLOW
        SIM["make simulate-drift<br/>(300 Coastal POST /predict)"] -->|"NGINX 50/50"| PROD_NS
        PROD_NS -.->|"2s /metrics KS Drift >= 30%"| GRAF["Grafana Unified Alerting + Relay<br/>(MicaDataDriftAutoHeal • 5m Lock)"]
        GRAF ==>|"Webhook Dispatches WF2"| TRAIN
        PROD_NS -.->|"Headless GET /logs/recent (X only)"| RAW
    end

    CSV -->|"clean_mica.csv"| TRAIN
    MLFLOW -->|"Exports model.onnx"| DHUB
    KUST -->|"15s GitOps Sync"| ARGO
```
