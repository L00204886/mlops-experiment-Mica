#!/usr/bin/env bash
# ==============================================================================
# Portable Environment & Manifest Configurator (scripts/configure_env.sh)
# ==============================================================================
# Subcommands:
#   - init           : Create `.env` from `.env.example` if `.env` does not exist
#   - check          : Validate `.env` / environment variables and print active config summary
#   - sync|configure : Propagate `.env` values into kind-config.yaml, k8s/argocd-app.yaml,
#                      k8s/infra/github-runner.yaml, Kustomize overlays, and Ingress manifests
#   - github-secrets : Sync `.env` secrets & variables (DOCKERHUB_USERNAME, DOCKERHUB_TOKEN,
#                      IMAGE_NAME, CLUSTER_NAME, MIN_R2, DRIFT_THRESHOLD) to GitHub Actions via `gh`

set -euo pipefail

ACTION="${1:-check}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

load_env_files() {
  if [[ -f ".env.example" ]]; then
    set -a
    # shellcheck disable=SC1091
    source ".env.example"
    set +a
  fi
  if [[ -f ".env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source ".env"
    set +a
  fi

  # Normalize & derive composite variables if left blank
  GITHUB_USER="${GITHUB_USER:-L00204886}"
  REPO_NAME="${REPO_NAME:-mlops-experiment-Mica}"
  GITHUB_REPO="${GITHUB_REPO:-${GITHUB_USER}/${REPO_NAME}}"
  GIT_BRANCH="${GIT_BRANCH:-main}"

  DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-l00204886}"
  DOCKERHUB_USER_LOWER="$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')"
  IMAGE_REPO="${IMAGE_REPO:-donegal-mica-api}"
  IMAGE_NAME="${IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${IMAGE_REPO}}"

  CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
  APP_NAME="${APP_NAME:-donegal-mica-api}"
  ARGOCD_APP_NAME="${ARGOCD_APP_NAME:-donegal-mica-risk-platform}"
  INGRESS_HTTP_PORT="${INGRESS_HTTP_PORT:-8080}"
  INGRESS_HTTPS_PORT="${INGRESS_HTTPS_PORT:-8443}"
  MLFLOW_NODEPORT_HOST="${MLFLOW_NODEPORT_HOST:-3000}"
  LOCAL_SERVE_PORT="${LOCAL_SERVE_PORT:-5050}"

  APP_HOST="${APP_HOST:-mica.localtest.me}"
  MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
  ARGOCD_HOST="${ARGOCD_HOST:-argocd.localtest.me}"

  INSTALL_ARGOCD="${INSTALL_ARGOCD:-true}"
  INSTALL_RUNNER="${INSTALL_RUNNER:-true}"
  RUNNER_NAME="${RUNNER_NAME:-kind-mlops-worker-runner}"
  RUNNER_LABELS="${RUNNER_LABELS:-kind-cluster,mlops-kind}"

  DATA_ROWS="${DATA_ROWS:-500}"
  RANDOM_SEED="${RANDOM_SEED:-42}"
  MIN_R2="${MIN_R2:-0.80}"
  DRIFT_THRESHOLD="${DRIFT_THRESHOLD:-0.30}"
  MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-donegal-mica-risk-prediction}"
  MLFLOW_MODEL_NAME="${MLFLOW_MODEL_NAME:-donegal-mica-rf-onnx}"
}

init_env() {
  if [[ ! -f ".env" ]]; then
    if [[ -f ".env.example" ]]; then
      cp ".env.example" ".env"
      echo "[configure_env] Created .env from .env.example."
    else
      echo "[configure_env] ERROR: .env.example not found!" >&2
      exit 1
    fi
  else
    echo "[configure_env] .env already exists (edit .env to customize settings)."
  fi
}

check_env() {
  load_env_files
  local token_status="NOT SET (local-only image builds)"
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    token_status="SET (****${DOCKERHUB_TOKEN: -4})"
  fi

  cat <<EOF
==============================================================================
  ACTIVE MLOPS ENVIRONMENT CONFIGURATION (.env)
==============================================================================
  [GitHub & GitOps]
    GITHUB_USER            = ${GITHUB_USER}
    REPO_NAME              = ${REPO_NAME}
    GITHUB_REPO            = ${GITHUB_REPO}
    GIT_BRANCH             = ${GIT_BRANCH}

  [Docker Hub & Image]
    DOCKERHUB_USERNAME     = ${DOCKERHUB_USERNAME}
    DOCKERHUB_TOKEN        = ${token_status}
    IMAGE_REPO             = ${IMAGE_REPO}
    IMAGE_NAME             = ${IMAGE_NAME}

  [KinD Kubernetes & Ingress]
    CLUSTER_NAME           = ${CLUSTER_NAME}
    APP_NAME               = ${APP_NAME}
    ARGOCD_APP_NAME        = ${ARGOCD_APP_NAME}
    INGRESS_HTTP_PORT      = ${INGRESS_HTTP_PORT}
    INGRESS_HTTPS_PORT     = ${INGRESS_HTTPS_PORT}
    APP_HOST               = ${APP_HOST}
    MLFLOW_HOST            = ${MLFLOW_HOST}
    ARGOCD_HOST            = ${ARGOCD_HOST}
    RUNNER_NAME            = ${RUNNER_NAME} (${RUNNER_LABELS})

  [MLOps Pipeline & MLflow]
    DATA_ROWS              = ${DATA_ROWS} (seed=${RANDOM_SEED})
    MIN_R2                 = ${MIN_R2}
    DRIFT_THRESHOLD        = ${DRIFT_THRESHOLD}
    MLFLOW_EXPERIMENT_NAME = ${MLFLOW_EXPERIMENT_NAME}
    MLFLOW_MODEL_NAME      = ${MLFLOW_MODEL_NAME}
==============================================================================
EOF
}

sync_manifests() {
  load_env_files
  echo "[configure_env] Synchronizing declarative Kubernetes, Kustomize & KinD manifests from .env..."

  # 1. kind-config.yaml
  if [[ -f "kind-config.yaml" ]]; then
    sed -i.bak -E "s|^name: .*|name: ${CLUSTER_NAME}|g" kind-config.yaml
    rm -f kind-config.yaml.bak
    echo "  - Updated kind-config.yaml (name: ${CLUSTER_NAME})"
  fi

  # 2. k8s/argocd-app.yaml
  if [[ -f "k8s/argocd-app.yaml" ]]; then
    sed -i.bak -E "s|^  name: .*|  name: ${ARGOCD_APP_NAME}|g" k8s/argocd-app.yaml
    sed -i.bak -E "s|repoURL: .*|repoURL: https://github.com/${GITHUB_REPO}.git|g" k8s/argocd-app.yaml
    sed -i.bak -E "s|targetRevision: .*|targetRevision: ${GIT_BRANCH}|g" k8s/argocd-app.yaml
    rm -f k8s/argocd-app.yaml.bak
    echo "  - Updated k8s/argocd-app.yaml (repoURL: https://github.com/${GITHUB_REPO}.git, branch: ${GIT_BRANCH})"
  fi

  # 3. k8s/infra/github-runner.yaml
  if [[ -f "k8s/infra/github-runner.yaml" ]]; then
    sed -i.bak -E "/name: REPO_URL/{n;s|value: .*|value: \"https://github.com/${GITHUB_REPO}\"|;}" k8s/infra/github-runner.yaml
    sed -i.bak -E "/name: RUNNER_NAME/{n;s|value: .*|value: \"${RUNNER_NAME}\"|;}" k8s/infra/github-runner.yaml
    sed -i.bak -E "/name: LABELS/{n;s|value: .*|value: \"${RUNNER_LABELS}\"|;}" k8s/infra/github-runner.yaml
    rm -f k8s/infra/github-runner.yaml.bak
    echo "  - Updated k8s/infra/github-runner.yaml (REPO_URL: https://github.com/${GITHUB_REPO})"
  fi

  # 4. Kustomize image newName in k8s/base/kustomization.yaml & k8s/overlays/kind/kustomization.yaml
  for kfile in k8s/base/kustomization.yaml k8s/overlays/kind/kustomization.yaml; do
    if [[ -f "${kfile}" ]]; then
      sed -i.bak -E "s|newName: .*|newName: ${IMAGE_NAME}|g" "${kfile}"
      rm -f "${kfile}.bak"
      echo "  - Updated ${kfile} (newName: ${IMAGE_NAME})"
    fi
  done

  # 5. Ingress Hostnames (k8s/base/ingress.yaml, k8s/infra/mlflow.yaml, k8s/infra/argocd-ingress.yaml)
  if [[ -f "k8s/base/ingress.yaml" ]]; then
    sed -i.bak -E "s|- host: .*|- host: ${APP_HOST}|g" k8s/base/ingress.yaml
    rm -f k8s/base/ingress.yaml.bak
    echo "  - Updated k8s/base/ingress.yaml (host: ${APP_HOST})"
  fi
  if [[ -f "k8s/infra/mlflow.yaml" ]]; then
    sed -i.bak -E "s|- host: .*|- host: ${MLFLOW_HOST}|g" k8s/infra/mlflow.yaml
    rm -f k8s/infra/mlflow.yaml.bak
    echo "  - Updated k8s/infra/mlflow.yaml (host: ${MLFLOW_HOST})"
  fi
  if [[ -f "k8s/infra/argocd-ingress.yaml" ]]; then
    sed -i.bak -E "s|- host: .*|- host: ${ARGOCD_HOST}|g" k8s/infra/argocd-ingress.yaml
    rm -f k8s/infra/argocd-ingress.yaml.bak
    echo "  - Updated k8s/infra/argocd-ingress.yaml (host: ${ARGOCD_HOST})"
  fi

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/kind >/dev/null
    echo "[configure_env] Verified Kustomize overlay k8s/overlays/kind renders cleanly."
  fi
}

sync_github_secrets() {
  load_env_files
  if ! command -v gh >/dev/null 2>&1; then
    echo "[configure_env] ERROR: GitHub CLI (gh) is not installed." >&2
    exit 1
  fi

  echo "[configure_env] Syncing .env variables and secrets to GitHub repository ${GITHUB_REPO}..."

  # Set repository variables (non-sensitive configuration)
  gh variable set IMAGE_NAME --body "${IMAGE_NAME}" --repo "${GITHUB_REPO}"
  gh variable set CLUSTER_NAME --body "${CLUSTER_NAME}" --repo "${GITHUB_REPO}"
  gh variable set MIN_R2 --body "${MIN_R2}" --repo "${GITHUB_REPO}"
  gh variable set DRIFT_THRESHOLD --body "${DRIFT_THRESHOLD}" --repo "${GITHUB_REPO}"
  gh variable set MLFLOW_EXPERIMENT_NAME --body "${MLFLOW_EXPERIMENT_NAME}" --repo "${GITHUB_REPO}"
  gh variable set MLFLOW_MODEL_NAME --body "${MLFLOW_MODEL_NAME}" --repo "${GITHUB_REPO}"
  echo "  - Set GitHub Actions variables: IMAGE_NAME, CLUSTER_NAME, MIN_R2, DRIFT_THRESHOLD, MLFLOW_*"

  # Set repository secrets
  if [[ -n "${DOCKERHUB_USERNAME:-}" ]]; then
    gh secret set DOCKERHUB_USERNAME --body "${DOCKERHUB_USERNAME}" --repo "${GITHUB_REPO}"
    echo "  - Set GitHub Actions secret: DOCKERHUB_USERNAME"
  fi
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    gh secret set DOCKERHUB_TOKEN --body "${DOCKERHUB_TOKEN}" --repo "${GITHUB_REPO}"
    echo "  - Set GitHub Actions secret: DOCKERHUB_TOKEN"
  else
    echo "  - Note: DOCKERHUB_TOKEN is empty in .env; skipped setting DOCKERHUB_TOKEN secret."
  fi
  echo "[configure_env] GitHub Actions secrets and variables synchronized for ${GITHUB_REPO}."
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
