# ==============================================================================
# Donegal Mica Structural Risk MLOps Platform - Unified Makefile
# ==============================================================================
# Loads configuration from `.env` (falling back to `.env.example` in CI).
# Used identically for local development, 3-node KinD cluster lifecycle control,
# gated `testing` -> MLflow Validation -> `production` promotion, and all 4 workflows.

SHELL := /bin/bash

-include .env

PYTHON := $(or $(PYTHON),$(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python; fi))
PIP := $(or $(PIP),$(shell if [ -x .venv/bin/pip ]; then echo .venv/bin/pip; else echo pip; fi))
PYTEST := $(or $(PYTEST),$(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi))
GUNICORN := $(or $(GUNICORN),$(shell if [ -x .venv/bin/gunicorn ]; then echo .venv/bin/gunicorn; else echo gunicorn; fi))

GITHUB_USER ?= L00204886
REPO_NAME ?= mlops-experiment-Mica
GITHUB_REPO ?= $(GITHUB_USER)/$(REPO_NAME)
GIT_BRANCH ?= main

DOCKERHUB_USERNAME ?= l00204886
IMAGE_REPO ?= donegal-mica-api
IMAGE_NAME := $(or $(IMAGE_NAME),$(shell echo "$(DOCKERHUB_USERNAME)" | tr '[:upper:]' '[:lower:]')/$(IMAGE_REPO))
MAJOR_MINOR := $(or $(MAJOR_MINOR),$(shell if [ -f VERSION ]; then cut -d. -f1-2 VERSION | tr -d '[:space:]'; else echo 1.2; fi))
MODEL_VER := $(or $(MODEL_VER),$(shell python3 -c 'import json; d=json.load(open("artifacts/model_metadata.json")); print(d.get("registered_model_version") or d.get("model_version") or "1")' 2>/dev/null || echo 1))
SEMVER := $(or $(SEMVER),$(MAJOR_MINOR).$(MODEL_VER))
SHORT_SHA := $(or $(SHORT_SHA),$(shell git rev-parse --short=7 HEAD 2>/dev/null || echo local))
IMAGE_TAG := $(or $(IMAGE_TAG),v$(SEMVER)-g$(SHORT_SHA))

CLUSTER_NAME ?= donegal-mica-mlops
TESTING_NAMESPACE ?= testing
PRODUCTION_NAMESPACE ?= production
LOCAL_SERVE_PORT ?= 5050
PORT ?= $(LOCAL_SERVE_PORT)
DATA_ROWS ?= 500
RANDOM_SEED ?= 42
MIN_R2 ?= 0.80
DRIFT_THRESHOLD ?= 0.30

export GITHUB_USER REPO_NAME GITHUB_REPO GIT_BRANCH DOCKERHUB_USERNAME DOCKERHUB_TOKEN \
       IMAGE_REPO IMAGE_NAME MAJOR_MINOR MODEL_VER SEMVER SHORT_SHA IMAGE_TAG \
       CLUSTER_NAME TESTING_NAMESPACE PRODUCTION_NAMESPACE LOCAL_SERVE_PORT PORT \
       DATA_ROWS RANDOM_SEED MIN_R2 DRIFT_THRESHOLD

.PHONY: help env-init env-check configure github-secrets \
        version bump-minor bump-major verify-alignment \
        install generate-data clean-data ingest-clean test train ensure-artifacts \
        docker-build-push deploy-testing validate-testing promote-production gitops-promote \
        drift-check drift-retrain kustomize-build \
        kind-bootstrap kind-start kind-stop kind-restart kind-delete kind-recreate \
        kind-deploy kind-tls kind-runner k8s-status k8s-info argocd-info dockerhub-status serve all

##@ 1. Help, Environment Configuration (.env) & Portability
help: ## Show available MLOps pipeline, .env configuration, and KinD cluster targets
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

env-init: ## Initialize local .env file from .env.example if not already present
	bash scripts/configure_env.sh init

env-check: ## Validate and display active configuration loaded from .env
	bash scripts/configure_env.sh check

configure: ## Sync .env settings into all K8s/Kustomize (testing & production)/KinD/ArgoCD YAML files
	bash scripts/configure_env.sh configure

github-secrets: ## Push .env secrets & variables to GitHub Actions via gh CLI
	bash scripts/configure_env.sh github-secrets

version: ## Print current unified Semantic Version (MAJOR.MINOR.MLFLOW_VER) + Git SHA release tag
	@echo "SEMVER=v$(SEMVER) (MLflow Model v$(MODEL_VER)) | SHORT_SHA=g$(SHORT_SHA) | IMAGE_TAG=$(IMAGE_TAG)"

bump-minor: ## Bump Semantic Version MINOR (e.g. 1.2 -> 1.3) in VERSION file
	bash scripts/pipeline.sh bump-version minor

bump-major: ## Bump Semantic Version MAJOR (e.g. 1.x -> 2.0) in VERSION file
	bash scripts/pipeline.sh bump-version major

all: ingest-clean train test validate-testing drift-check ## Run complete local MLOps pipeline + pytest + testing validation + drift check

##@ 2. MLOps Pipeline Stages & Gated Testing -> Production Promotion
install: ## Install Python dependencies from requirements.txt
	$(PYTHON) -m pip install --upgrade pip && $(PIP) install -r requirements.txt

generate-data: ## Stage 1A: Generate synthetic Donegal Mica raw dataset with quality defects
	$(PYTHON) src/generate_data.py --output data/raw/mica_houses.csv --rows $(DATA_ROWS) --seed $(RANDOM_SEED)

clean-data: ## Stage 1B: Deduplicate, impute medians, drop leakage columns & validate Pandera schema
	$(PYTHON) src/clean_preprocess.py --input data/raw/mica_houses.csv --output data/processed/clean_mica.csv

ingest-clean: generate-data clean-data ## Stage 1: Execute full data ingestion, cleaning & Pandera validation

train: ## Stage 2: Train RandomForestRegressor, register @candidate in MLflow, enforce R2 >= 0.80 gate & export ONNX
	PYTHON_BIN="$(PYTHON)" MIN_R2="$(MIN_R2)" bash scripts/pipeline.sh train

ensure-artifacts: ## Ensure model.onnx and reference_data.csv exist before container build or drift monitoring
	PYTHON_BIN="$(PYTHON)" bash scripts/pipeline.sh ensure-artifacts

test: ## Run end-to-end pytest verification suite
	$(PYTEST) -v

docker-build-push: ## Stage 3A: Build Model-Baked ONNX Docker image and push to Docker Hub (when secrets set)
	PYTHON_BIN="$(PYTHON)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/pipeline.sh docker-build-push

deploy-testing: ## Stage 3B: Update k8s/overlays/testing image tag & deploy candidate build to 'testing' namespace
	PYTHON_BIN="$(PYTHON)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/pipeline.sh deploy-testing

validate-testing: ## Stage 3C: Run 4-gate validation against 'testing' namespace, log to MLflow & promote alias -> @production
	PYTHON_BIN="$(PYTHON)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/pipeline.sh validate-testing

promote-production: ## Stage 3D: Promote validated build to 'production' Kustomize overlay & commit [skip ci] to main
	PYTHON_BIN="$(PYTHON)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/pipeline.sh promote-production

gitops-promote: ## Stage 3 Full Gate: deploy-testing -> validate-testing (MLflow @production) -> promote-production
	PYTHON_BIN="$(PYTHON)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/pipeline.sh gitops-promote

drift-check: ## Stage 4A: Run Evidently drift monitor locally (with simulated distribution shift)
	PYTHON_BIN="$(PYTHON)" SIMULATE_DRIFT="true" TRIGGER_WORKFLOW="false" bash scripts/pipeline.sh drift-retrain

drift-retrain: ## Stage 4B: Run Evidently drift check in CI and dispatch Stage 2 retraining if drift detected
	PYTHON_BIN="$(PYTHON)" bash scripts/pipeline.sh drift-retrain

##@ 3. KinD Multi-Node Cluster Lifecycle (Bootstrap, Start, Stop, Delete & Runner)
kind-bootstrap: ## Bootstrap everything (Artifacts -> Image -> 3-Node KinD -> Ingress -> MLflow -> Testing Gate -> Production)
	PYTHON_BIN="$(PYTHON)" CLUSTER_NAME="$(CLUSTER_NAME)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/kind_cluster.sh bootstrap

kind-start: ## Start a stopped 3-node KinD cluster and wait until NGINX Ingress, testing & production pods are healthy
	PYTHON_BIN="$(PYTHON)" CLUSTER_NAME="$(CLUSTER_NAME)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/kind_cluster.sh start

kind-stop: ## Gracefully stop the 3-node KinD cluster containers without losing state
	CLUSTER_NAME="$(CLUSTER_NAME)" bash scripts/kind_cluster.sh stop

kind-restart: ## Restart the 3-node KinD cluster containers and verify readiness
	PYTHON_BIN="$(PYTHON)" CLUSTER_NAME="$(CLUSTER_NAME)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/kind_cluster.sh restart

kind-delete: ## Delete and tear down the 3-node KinD cluster completely
	CLUSTER_NAME="$(CLUSTER_NAME)" bash scripts/kind_cluster.sh delete

kind-recreate: ## Delete existing KinD cluster and bootstrap a fresh 3-node cluster from scratch
	PYTHON_BIN="$(PYTHON)" CLUSTER_NAME="$(CLUSTER_NAME)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/kind_cluster.sh recreate

kind-deploy: ## Deploy/update TLS certs, testing overlay, run 4-gate MLflow validation, and promote to production namespace
	PYTHON_BIN="$(PYTHON)" CLUSTER_NAME="$(CLUSTER_NAME)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/kind_cluster.sh deploy

kind-tls: ## Generate/install trusted mkcert TLS certificates for https://*.localtest.me and sync K8s TLS secrets
	CLUSTER_NAME="$(CLUSTER_NAME)" bash scripts/kind_cluster.sh tls

kind-runner: ## Register/refresh the in-cluster GitHub Actions self-hosted runner pod inside KinD
	CLUSTER_NAME="$(CLUSTER_NAME)" bash scripts/kind_cluster.sh register-runner

##@ 4. Kubernetes Observability, URLs, Credentials & Local Serving
kustomize-build: ## Render and validate both 'testing' and 'production' Kustomize overlays
	kubectl kustomize k8s/overlays/testing >/dev/null
	kubectl kustomize k8s/overlays/production

k8s-status: ## Check live Kubernetes node, testing/production namespace, ingress, runner & canary health status
	bash scripts/k8s_status.sh all

verify-alignment: ## Verify 3-way provenance alignment between Pod Baked ONNX SHA-256, K8s Container Image Tag & MLflow Registry
	bash scripts/k8s_status.sh alignment

k8s-info: ## Show URLs and credentials for Testing & Production Flask Apps, ArgoCD, MLflow, and Runner
	bash scripts/k8s_status.sh info

argocd-info: ## Alias for k8s-info: print ArgoCD Ingress URL and initial admin password
	bash scripts/k8s_status.sh info

dockerhub-status: ## Query live Docker Hub Registry tags, digests, and push timestamps for l00204886/donegal-mica-api
	bash scripts/k8s_status.sh dockerhub

serve: ## Run the Flask + ONNX Runtime API & UI standalone via Gunicorn (outside Kubernetes)
	$(GUNICORN) --bind 0.0.0.0:$(PORT) --workers 2 src.app:app
