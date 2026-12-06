# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Donegal Mica Structural Risk MLOps Platform — Unified Makefile
# ==============================================================================
# Thin, declarative entrypoint invoked identically on developer laptops and in
# GitHub Actions. All environment & SemVer logic lives in `scripts/common.sh`.
# ==============================================================================

SHELL := /bin/bash

PYTHON := $(or $(PYTHON),$(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python; fi))
PIP    := $(or $(PIP),$(shell if [ -x .venv/bin/pip ]; then echo .venv/bin/pip; else echo pip; fi))
PYTEST := $(or $(PYTEST),$(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi))

# Silence known upstream Pydantic v2 / SciPy DeprecationWarnings inside pinned mlflow<3 & evidently<0.5
PYTEST_WARN_FLAGS := -W ignore::DeprecationWarning:mlflow.utils.pydantic_utils \
                     -W ignore::DeprecationWarning:mlflow.gateway.config \
                     -W ignore::DeprecationWarning:mlflow.types.chat \
                     -W ignore::DeprecationWarning:evidently.utils.visualizations

export PYTHON_BIN := $(PYTHON)

.PHONY: help env-init env-check configure github-secrets github-rules github-rules-off \
        install install-relay ingest-clean train test test-relay select-runner \
        docker-build-push deploy-testing validate-testing promote-production \
        relay-build-push relay-deploy-gitops relay-release ci cd \
        drift-check simulate-drift all \
        kind-up kind-recreate mlflow-reset kind-start kind-stop kind-delete \
        relay-deploy k8s-status dockerhub-status

##@ 1. Configuration (.env)
help: ## Show available .env configuration, MLOps pipeline, and KinD cluster targets
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

env-init: ## Initialize local .env from .env.example if not already present
	bash scripts/configure_env.sh init

env-check: ## Display active .env configuration and unified SemVer tag
	bash scripts/configure_env.sh check

configure: ## Sync .env settings into all K8s, Kustomize, KinD & ArgoCD YAML manifests
	bash scripts/configure_env.sh configure

github-secrets: ## Push .env secrets & variables to GitHub Actions via gh CLI
	bash scripts/configure_env.sh github-secrets

github-rules: ## Enable GitHub branch rulesets (PR-gated 'main' + automated 'gitops')
	bash scripts/configure_env.sh github-rules active

github-rules-off: ## Disable PR ruleset on 'main' so direct 'git push' works during fast iteration
	bash scripts/configure_env.sh github-rules-off

##@ 2. MLOps Pipeline (Stages 1-4) & CI/CD Parity
install: ## Install Python dependencies from requirements/pipeline.txt
	$(PYTHON) -m pip install --upgrade pip && $(PIP) install -r requirements/pipeline.txt

install-relay: ## Install minimal test dependencies (pytest & PyYAML) for relay CI
	$(PIP) install -q pytest pyyaml

select-runner: ## Resolve GitHub Actions runner target (kind-cluster vs ubuntu-latest)
	bash scripts/pipeline.sh select-runner

ingest-clean: ## Stage 1: Generate raw Donegal Mica CSV, drop leakage & validate Pandera contract
	bash scripts/pipeline.sh ingest-clean

train: ## Stage 2: Train RandomForest, enforce R2 >= 0.80 gate, register @testing & export ONNX
	bash scripts/pipeline.sh train

test: ## Run full pytest verification suite (pipeline + relay)
	$(PYTEST) -v $(PYTEST_WARN_FLAGS)

test-relay: ## Run standalone relay unit and contract tests (tests/test_relay.py)
	$(PYTEST) -v tests/test_relay.py

docker-build-push: ## Stage 3A: Build slim ONNX container and push SemVer + SHA tags to Docker Hub
	bash scripts/pipeline.sh docker-build-push

deploy-testing: ## Stage 3B: Push candidate newTag to gitops branch (k8s/overlays/testing) & deploy to 'testing'
	bash scripts/pipeline.sh deploy-testing

validate-testing: ## Stage 3C: Run 5-check validation gate on 'testing' & promote MLflow -> @production
	bash scripts/pipeline.sh validate-testing

promote-production: ## Stage 3D: Promote validated newTag to gitops branch (k8s/overlays/production)
	bash scripts/pipeline.sh promote-production

relay-build-push: ## Stage 4R-A: Build multi-arch docker/Dockerfile.relay and push v<RELAY_VERSION>-gSHA
	bash scripts/pipeline.sh relay-build-push

relay-deploy-gitops: ## Stage 4R-B: Update k8s/relay on gitops branch and verify ArgoCD relay health
	bash scripts/pipeline.sh relay-deploy-gitops

ci: ingest-clean test ## Replicate Workflow 1 (CI) locally: ingest-clean -> test

cd: train docker-build-push deploy-testing validate-testing promote-production ## Replicate Workflows 2+3 (CT+CD) locally (set COMMIT_AND_PUSH=false for dry-run)

relay-release: test-relay relay-build-push relay-deploy-gitops ## Replicate Workflow 4 (Relay CI/CD) locally (set COMMIT_AND_PUSH=false for dry-run)

drift-check: ## Stage 4: Generate offline Evidently HTML drift report (artifacts/drift_report.html)
	bash scripts/pipeline.sh drift-check

simulate-drift: ## Send 300 coastal-surge POST /predict requests to production to trigger Grafana Auto-Heal
	$(PYTHON) scripts/simulate_drift.py

all: ingest-clean train test validate-testing drift-check ## Run full local MLOps pipeline + pytest + gate + drift check

##@ 3. KinD Cluster & Live Status
kind-up: ## Provision/verify 3-node KinD cluster, mkcert HTTPS (:443), MLflow, ArgoCD & workloads
	bash scripts/kind_cluster.sh up

kind-recreate: ## Delete existing KinD cluster and rebuild from scratch (preserving .mlflow-data)
	bash scripts/kind_cluster.sh recreate

mlflow-reset: ## Wipe local MLflow history (.mlflow-data) and re-hydrate only the active @production model
	bash scripts/kind_cluster.sh mlflow-reset

kind-start: ## Resume stopped KinD containers and wait until pods are healthy
	bash scripts/kind_cluster.sh start

kind-stop: ## Stop KinD containers without losing cluster state
	bash scripts/kind_cluster.sh stop

kind-delete: ## Destroy the 3-node KinD cluster completely
	bash scripts/kind_cluster.sh delete

relay-deploy: ## Build docker/Dockerfile.relay, load into KinD, and roll out github-dispatch-relay
	bash scripts/kind_cluster.sh relay-deploy

k8s-status: ## 5-section dashboard: Nodes, Pods, ArgoCD, HTTPS (:443) Health/Creds & Docker Hub
	bash scripts/k8s_status.sh all

dockerhub-status: ## Query live Docker Hub OCI Registry tags & SHA-256 digests
	bash scripts/k8s_status.sh dockerhub
