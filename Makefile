# ==============================================================================
# Donegal Mica Structural Risk MLOps Platform - Unified Makefile
# ==============================================================================
# Used identically for local development and all 4 GitHub Actions CI/CD/CT workflows.

SHELL := /bin/bash
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python; fi)
PIP ?= $(shell if [ -x .venv/bin/pip ]; then echo .venv/bin/pip; else echo pip; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
GUNICORN ?= $(shell if [ -x .venv/bin/gunicorn ]; then echo .venv/bin/gunicorn; else echo gunicorn; fi)

IMAGE_NAME ?= l00204886/donegal-mica-api
IMAGE_TAG ?= $(shell git rev-parse HEAD 2>/dev/null || echo latest)
PORT ?= 5050

.PHONY: help install generate-data clean-data ingest-clean test train ensure-artifacts \
        drift-check drift-retrain docker-build-push gitops-promote kustomize-build \
        kind-deploy k8s-status k8s-info argocd-info serve all

help: ## Show available MLOps pipeline targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install Python dependencies from requirements.txt
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install -r requirements.txt

generate-data: ## Stage 1A: Generate synthetic Donegal Mica raw dataset with quality defects
	$(PYTHON) src/generate_data.py --output data/raw/mica_houses.csv --rows 500 --seed 42

clean-data: ## Stage 1B: Deduplicate, impute medians, drop leakage columns & validate Pandera schema
	$(PYTHON) src/clean_preprocess.py --input data/raw/mica_houses.csv --output data/processed/clean_mica.csv

ingest-clean: generate-data clean-data ## Stage 1: Execute full data ingestion, cleaning & Pandera validation

test: ## Run end-to-end pytest verification suite
	$(PYTEST) -v

train: ## Stage 2: Train RandomForestRegressor, log to MLflow, enforce R2 >= 0.80 gate & export ONNX
	PYTHON_BIN="$(PYTHON)" bash scripts/train_pipeline.sh

ensure-artifacts: ## Ensure model.onnx and reference_data.csv exist before container build or drift monitoring
	PYTHON_BIN="$(PYTHON)" bash scripts/ensure_artifacts.sh

drift-check: ## Stage 4A: Run Evidently drift monitor locally (with simulated distribution shift)
	PYTHON_BIN="$(PYTHON)" SIMULATE_DRIFT="true" TRIGGER_WORKFLOW="false" bash scripts/drift_check_retrain.sh

drift-retrain: ## Stage 4B: Run Evidently drift check in CI and dispatch Stage 2 retraining if drift detected
	PYTHON_BIN="$(PYTHON)" bash scripts/drift_check_retrain.sh

docker-build-push: ## Stage 3A: Build Model-Baked ONNX Docker image and push to Docker Hub (when secrets set)
	PYTHON_BIN="$(PYTHON)" IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/docker_build_push.sh

gitops-promote: ## Stage 3B: Update image tag in Kustomize manifests and commit [skip ci] to main
	IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/gitops_promote.sh

kustomize-build: ## Render and validate Kubernetes manifests via Kustomize overlay (k8s/overlays/kind)
	kubectl kustomize k8s/overlays/kind

kind-deploy: ## Deploy Model-Baked container & Kustomize manifests to local KinD Kubernetes cluster
	IMAGE_NAME="$(IMAGE_NAME)" IMAGE_TAG="$(IMAGE_TAG)" bash scripts/kind_deploy.sh

k8s-status: ## Check live Kubernetes node, deployment, pod, ingress, and canary health status + URLs/credentials
	bash scripts/k8s_status.sh all

k8s-info: ## Show URLs and credentials for Flask App (NGINX Ingress), ArgoCD, MLflow, and MinIO
	bash scripts/k8s_status.sh info

argocd-info: ## Ensure ArgoCD is running, forward https://localhost:8444, and print admin credentials
	bash scripts/k8s_status.sh info

serve: ## Run the Flask + ONNX Runtime API & UI locally via Gunicorn
	$(GUNICORN) --bind 0.0.0.0:$(PORT) --workers 2 src.app:app

all: ingest-clean train test drift-check ## Run complete local MLOps pipeline + test suite + drift check
