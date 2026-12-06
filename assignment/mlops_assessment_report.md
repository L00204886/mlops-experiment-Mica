# MLOps Pipeline: Design and Implementation

**Course:** Big Data Architecture | **Module:** Big Data Architecture & MLOps  
**Student:** Eamon Foy (L00204886) | **Lecturer:** Ms Edwina Sweeney (edwina.sweeney@atu.ie)

## 1. Introduction

Defective concrete blocks containing mica and pyrrhotite affect thousands of County Donegal homes, requiring structured evaluation under Irish Standard I.S. 465:2018 (NSAI, 2018). This project delivers an automated MLOps pipeline for dwelling risk scoring (`mica_risk_score`, `0.0` to `10.0`), classifying risk as `LOW` (`< 4.0`), `MODERATE` (`4.0-6.99`), or `HIGH` (`>= 7.0`, `remediation_priority=True`). Rather than isolating notebooks from operations (Sculley et al., 2015), one repository coordinates data validation, gated ONNX packaging, multi-architecture GitOps delivery, and drift retraining through `Makefile` targets and GitHub Actions.

## 2. MLOps Strategy and Architecture

The architecture covers all six MLOps lifecycle stages: data validation, training, container packaging, GitOps delivery, serving, and drift retraining (Kreuzberger et al., 2023). Synthetic dwelling data (`DATA_ROWS=500`, `year_built` `1970-2024`) includes 15 missing `rainfall_index`, 10 negative `crack_severity`, and 5 duplicate records (`505` raw rows). Cleaning strips `house_id` and `latent_exposure` to prevent leakage, validates schemas via Pandera (Bantilan, 2020), and computes `dataset_sha256`. A scikit-learn `RandomForestRegressor` (`200` trees, `max_depth=12`, `min_samples_leaf=2`, `random_state=42`) trained on an `80/20` split with 5-fold cross-validation must pass `R² >= 0.80` before export to ONNX (`opset=15`, parity `< 1e-4` against ONNX Runtime) and MLflow registration (`@candidate`, `@testing`, `@production`) (Zaharia et al., 2018; ONNX Runtime Developers, 2024).

For serving (`docker/Dockerfile`), `python:3.11-slim` installs five packages (`numpy`, `onnxruntime`, `flask`, `gunicorn`, `prometheus-client`), runs Gunicorn (`1` worker, `4` threads; Pallets Projects, 2024), and bakes `/app/artifacts/{model.onnx, reference_data.csv, model_metadata.json}` into multi-architecture (`linux/amd64`, `linux/arm64`) OCI images (Docker Inc., 2024).

| Aspect | Model-Baked Image (Chosen) | Model-Fetched at Startup |
| :--- | :--- | :--- |
| Reproducibility | Immutable OCI digest binds code and ONNX weights | Runtime weights vary across MLflow aliases |
| Security | Zero registry tokens inside cluster pods | Pods require runtime MLflow read credentials |
| Trade-off | Model updates rebuild images; rollbacks stay atomic | Hot weight swaps risk startup fetch failures |

Workloads run in a 3-node KinD cluster (`1` `control-plane` with NGINX Ingress over `mkcert` TLS and `./.mlflow-data` persistence; `2` `serving-worker` nodes with `podAntiAffinity`) reconciled every `15s` by ArgoCD (`donegal-mica-testing`, `donegal-mica-production`, `donegal-mica-relay`) (Kubernetes Authors, 2024).

## 3. Branching Strategy

Development occurs on short-lived branches merged into protected `main` via CI-gated pull requests. Kustomize overlays (`k8s/overlays/testing`, `k8s/overlays/production`, `k8s/relay`) live on an isolated `gitops` branch updated via detached `git worktree` commits during deployment so manifest edits never re-trigger `main` builds. Path filters exclude documentation edits from training and isolate relay changes to Workflow 4.

## 4. CI/CD and Continuous Training Workflows

Four GitHub Actions workflows execute under shared `mlops-release-pipeline` concurrency controls (GitHub Inc., 2024):

1. **Workflow 1 (`1-ingest-clean.yml`, CI):** Runs on PRs and code pushes to `main` (ignoring docs and relay paths), executing `make install`, `make ingest-clean`, and `make test` (`8` tests), then archiving cleaned CSV artifacts.
2. **Workflow 2 (`2-train-register.yml`, CT):** Triggered after Workflow 1 or via drift dispatch. It selects `kind-cluster` or `ubuntu-latest` via `make select-runner`, runs `make train` (`--ingest-live-logs` harvests production pod inputs labeled by the I.S. 465 oracle), and assigns `@candidate`.
3. **Workflow 3 (`3-build-deploy.yml`, CD):** Pushes multi-arch images, verifies manifest platforms, promotes `testing` on `gitops`, passes five live HTTP/metric gates for `@testing`, promotes `production` across headless pod IPs, and sets `@production`.
4. **Workflow 4 (`4-relay-release.yml`, Relay CD):** Triggered on relay or `RELAY_VERSION` pushes to `main`, running `make test-relay` (`4` tests) and deploying `docker/Dockerfile.relay` to `k8s/relay/`.

In `mlops-infra`, Prometheus scrapes `/metrics` every `2s` while the API runs a rolling two-sample Kolmogorov-Smirnov test (`>= 100` samples in a `300`-row/`30`-day window, `p < 0.05`, `D >= 0.25`, drifted feature share `>= 0.30`). When `MicaDataDriftAutoHeal` triggers (`10s` evaluation/`10s` pending), Grafana calls `github-dispatch-relay` (`mlops-infra:9095/webhook`, `300s` cooldown) to launch Workflow 2. Evidently `DataDriftPreset` supports offline audits via `make drift-check` (Evidently AI, 2024).

## 5. Conclusion

The solution demonstrates automated schema checks, ONNX runtime serving, multi-architecture GitOps promotion, and drift-driven retraining across local KinD and GitHub Actions. Remaining academic constraints include synthetic data labeled by an analytical oracle rather than empirical core surveys, single-host SQLite MLflow persistence, static `300s` alert cooldowns, and manually provisioned `DOCKERHUB_TOKEN` and `GITHUB_PAT` secrets. Future iterations should incorporate empirical structural survey records and external managed tracking databases.

## 6. References

- Bantilan, N. (2020). *Pandera: Statistical Data Validation of Pandas Dataframes*. SciPy 2020, 116-124.
- Docker Inc. (2024). *Multi-platform builds*. https://docs.docker.com/build/building/multi-platform/
- Evidently AI. (2024). *Evidently Documentation*. https://docs.evidentlyai.com
- GitHub Inc. (2024). *GitHub Actions Documentation*. https://docs.github.com/en/actions
- Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access, 11, 31866-31879.
- Kubernetes Authors. (2024). *Kubernetes Documentation*. https://kubernetes.io/docs/home/
- NSAI. (2018). *I.S. 465:2018: Assessment, testing and categorisation of damaged buildings incorporating concrete blocks containing certain deleterious materials (A1:2020)*.
- ONNX Runtime Developers. (2024). *ONNX Runtime*. https://onnxruntime.ai
- Pallets Projects. (2024). *Flask Documentation*. https://flask.palletsprojects.com/
- Sculley, D., et al. (2015). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS, 28, 2503-2511.
- Zaharia, M., et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. IEEE Data Eng. Bull., 41(4), 39-45.
