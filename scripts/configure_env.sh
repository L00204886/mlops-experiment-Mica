#!/usr/bin/env bash
# ==============================================================================
# Portable Environment & Manifest Configurator (scripts/configure_env.sh)
# ==============================================================================
# Subcommands: {init|check|configure|github-secrets}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"

ACTION="${1:-check}"

init_env() {
  if [[ ! -f ".env" ]]; then
    cp ".env.example" ".env"
    echo "[configure_env] Created .env from .env.example."
  else
    echo "[configure_env] .env already exists."
  fi
}

check_env() {
  load_project_env
  local token_status="NOT SET (local-only image builds)"
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    token_status="SET (****${DOCKERHUB_TOKEN: -4})"
  fi

  cat <<EOF
==============================================================================
  ACTIVE MLOPS ENVIRONMENT CONFIGURATION (.env)
==============================================================================
  [GitHub & GitOps]
    GITHUB_REPO            = ${GITHUB_REPO} (branch: ${GIT_BRANCH})
    ARGOCD_APPS            = ${ARGOCD_TEST_APP_NAME}, ${ARGOCD_APP_NAME}

  [Docker Hub & Unified SemVer Image]
    DOCKERHUB_USERNAME     = ${DOCKERHUB_USERNAME}
    DOCKERHUB_TOKEN        = ${token_status}
    IMAGE_NAME             = ${IMAGE_NAME} (tag: ${IMAGE_TAG})

  [KinD Cluster, Namespaces & HTTPS (:443) Ingress]
    CLUSTER_NAME           = ${CLUSTER_NAME}
    TESTING_NAMESPACE      = ${TESTING_NAMESPACE} (https://${APP_TEST_HOST})
    PRODUCTION_NAMESPACE   = ${PRODUCTION_NAMESPACE} (https://${APP_HOST})
    MLFLOW_URL             = https://${MLFLOW_HOST}
    ARGOCD_URL             = https://${ARGOCD_HOST}
    GRAFANA_URL            = https://${GRAFANA_HOST}

  [MLOps Thresholds]
    DATA_ROWS / SEED       = ${DATA_ROWS} / ${RANDOM_SEED}
    MIN_R2 / DRIFT_GATE    = ${MIN_R2} / ${DRIFT_THRESHOLD}
==============================================================================
EOF
}

sync_manifests() {
  load_project_env
  echo "[configure_env] Synchronizing Kubernetes, Kustomize & KinD manifests from .env..."

  if [[ -f "kind-config.yaml" ]]; then
    sed -i.bak -E "s|^name: .*|name: ${CLUSTER_NAME}|g" kind-config.yaml
    rm -f kind-config.yaml.bak
  fi

  if [[ -f "k8s/argocd-app.yaml" ]]; then
    sed -i.bak -E "s|repoURL: .*|repoURL: https://github.com/${GITHUB_REPO}.git|g" k8s/argocd-app.yaml
    sed -i.bak -E "s|targetRevision: .*|targetRevision: ${GIT_BRANCH}|g" k8s/argocd-app.yaml
    rm -f k8s/argocd-app.yaml.bak
  fi

  if [[ -f "k8s/infra/github-runner.yaml" ]]; then
    sed -i.bak -E "/name: REPO_URL/{n;s|value: .*|value: \"https://github.com/${GITHUB_REPO}\"|;}" k8s/infra/github-runner.yaml
    sed -i.bak -E "/name: RUNNER_NAME/{n;s|value: .*|value: \"${RUNNER_NAME}\"|;}" k8s/infra/github-runner.yaml
    sed -i.bak -E "/name: LABELS/{n;s|value: .*|value: \"${RUNNER_LABELS}\"|;}" k8s/infra/github-runner.yaml
    rm -f k8s/infra/github-runner.yaml.bak
  fi

  for kfile in \
    k8s/base/kustomization.yaml \
    k8s/overlays/testing/kustomization.yaml \
    k8s/overlays/production/kustomization.yaml; do
    if [[ -f "${kfile}" ]]; then
      sed -i.bak -E "s|newName: .*|newName: ${IMAGE_NAME}|g" "${kfile}"
      rm -f "${kfile}.bak"
    fi
  done

  if [[ -f "k8s/base/ingress.yaml" ]]; then
    sed -i.bak -E "s|- mica-prod\.localtest\.me|- ${APP_HOST}|g" k8s/base/ingress.yaml
    sed -i.bak -E "s|host: .*|host: ${APP_HOST}|g" k8s/base/ingress.yaml
    rm -f k8s/base/ingress.yaml.bak
  fi
  if [[ -f "k8s/overlays/testing/kustomization.yaml" ]]; then
    sed -i.bak -E "s|^namespace: .*|namespace: ${TESTING_NAMESPACE}|g" k8s/overlays/testing/kustomization.yaml
    sed -i.bak -E "s|- host: .*|- host: ${APP_TEST_HOST}|g" k8s/overlays/testing/kustomization.yaml
    rm -f k8s/overlays/testing/kustomization.yaml.bak
  fi
  if [[ -f "k8s/overlays/production/kustomization.yaml" ]]; then
    sed -i.bak -E "s|^namespace: .*|namespace: ${PRODUCTION_NAMESPACE}|g" k8s/overlays/production/kustomization.yaml
    rm -f k8s/overlays/production/kustomization.yaml.bak
  fi
  if [[ -f "k8s/infra/mlflow.yaml" ]]; then
    sed -i.bak -E "s|- host: .*|- host: ${MLFLOW_HOST}|g" k8s/infra/mlflow.yaml
    rm -f k8s/infra/mlflow.yaml.bak
  fi
  if [[ -f "k8s/infra/argocd-ingress.yaml" ]]; then
    sed -i.bak -E "s|- host: .*|- host: ${ARGOCD_HOST}|g" k8s/infra/argocd-ingress.yaml
    rm -f k8s/infra/argocd-ingress.yaml.bak
  fi

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/testing >/dev/null
    kubectl kustomize k8s/overlays/production >/dev/null
    echo "[configure_env] Verified Kustomize overlays (testing & production) render cleanly."
  fi
}

sync_github_secrets() {
  load_project_env
  if ! command -v gh >/dev/null 2>&1; then
    echo "[configure_env] ERROR: GitHub CLI (gh) is not installed." >&2
    exit 1
  fi

  echo "[configure_env] Syncing variables and secrets to GitHub repository ${GITHUB_REPO}..."
  for var_name in IMAGE_NAME CLUSTER_NAME TESTING_NAMESPACE PRODUCTION_NAMESPACE MIN_R2 DRIFT_THRESHOLD MLFLOW_EXPERIMENT_NAME MLFLOW_MODEL_NAME; do
    gh variable set "${var_name}" --body "${!var_name}" --repo "${GITHUB_REPO}"
  done

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]]; then
    gh secret set DOCKERHUB_USERNAME --body "${DOCKERHUB_USERNAME}" --repo "${GITHUB_REPO}"
  fi
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    gh secret set DOCKERHUB_TOKEN --body "${DOCKERHUB_TOKEN}" --repo "${GITHUB_REPO}"
    echo "[configure_env] Synced DOCKERHUB_USERNAME, DOCKERHUB_TOKEN, and 8 variables to ${GITHUB_REPO}."
  else
    echo "[configure_env] Note: DOCKERHUB_TOKEN is empty in .env; skipped secret update."
  fi
}

case "${ACTION}" in
  init)
    init_env
    check_env
    ;;
  check|status)
    check_env
    ;;
  sync|configure)
    init_env
    sync_manifests
    check_env
    ;;
  github-secrets|secrets)
    sync_github_secrets
    ;;
  *)
    echo "Usage: bash scripts/configure_env.sh {init|check|configure|github-secrets}"
    exit 1
    ;;
esac
