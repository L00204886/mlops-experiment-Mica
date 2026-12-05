#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Portable Environment & Manifest Configurator (scripts/configure_env.sh)
# ==============================================================================
# Keeps `.env` as the single source of truth across local dev, Kubernetes/KinD,
# Kustomize, ArgoCD, and GitHub Actions variables/secrets.
#
# Subcommands: {init|check|configure|github-secrets}
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"

ACTION="${1:-check}"

# Cross-platform (macOS + Linux) in-place `sed -E` helper that cleans up `.bak` files.
sed_inplace() {
  local file="$1"
  shift
  [[ -f "${file}" ]] || return 0
  local expr
  for expr in "$@"; do
    sed -i.bak -E "${expr}" "${file}"
  done
  rm -f "${file}.bak"
}

# ==============================================================================
# 1. Initialize & Inspect `.env`
# ==============================================================================
# Copies `.env.example` -> `.env` on first setup without overwriting an existing `.env`.
init_env() {
  if [[ ! -f ".env" ]]; then
    cp ".env.example" ".env"
    echo "[configure_env] Created .env from .env.example."
  else
    echo "[configure_env] .env already exists."
  fi
}

# Prints active GitHub, Docker Hub (token redacted), KinD HTTPS (:443), and MLOps gate settings.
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
    GITHUB_REPO            = ${GITHUB_REPO} (code: ${GIT_BRANCH} | gitops: ${GITOPS_BRANCH})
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
    DRIFT_WINDOW / MIN / D = ${DRIFT_WINDOW_SIZE} / ${DRIFT_MIN_SAMPLES} / ${DRIFT_LOOKBACK_DAYS}d
==============================================================================
EOF
}

# ==============================================================================
# 2. Propagate `.env` Values into Kubernetes, Kustomize & KinD Manifests
# ==============================================================================
# Propagates `.env` repo URLs, image names, namespaces, and `*.localtest.me` hosts into K8s/Kustomize YAMLs.
sync_manifests() {
  load_project_env
  echo "[configure_env] Synchronizing Kubernetes, Kustomize & KinD manifests from .env..."

  sed_inplace "kind-config.yaml" "s|^name: .*|name: ${CLUSTER_NAME}|g"
  sed_inplace "k8s/argocd-app.yaml" \
    "s|repoURL: .*|repoURL: https://github.com/${GITHUB_REPO}.git|g" \
    "s|targetRevision: .*|targetRevision: ${GITOPS_BRANCH}|g"
  sed_inplace "k8s/base/deployment.yaml" \
    "/name: GITHUB_REPO/{n;s|value: .*|value: \"${GITHUB_REPO}\"|;}" \
    "/name: GIT_BRANCH/{n;s|value: .*|value: \"${GIT_BRANCH}\"|;}" \
    "/name: GITOPS_BRANCH/{n;s|value: .*|value: \"${GITOPS_BRANCH}\"|;}"
  sed_inplace "k8s/infra/github-runner.yaml" \
    "/name: REPO_URL/{n;s|value: .*|value: \"https://github.com/${GITHUB_REPO}\"|;}" \
    "/name: RUNNER_NAME/{n;s|value: .*|value: \"${RUNNER_NAME}\"|;}" \
    "/name: LABELS/{n;s|value: .*|value: \"${RUNNER_LABELS}\"|;}"

  # Keep image repository name synchronized across base and both Kustomize overlays.
  local kfile
  for kfile in k8s/base/kustomization.yaml k8s/overlays/testing/kustomization.yaml k8s/overlays/production/kustomization.yaml; do
    sed_inplace "${kfile}" "s|newName: .*|newName: ${IMAGE_NAME}|g"
  done

  # Sync Ingress hostnames and overlay namespaces.
  sed_inplace "k8s/base/ingress.yaml" \
    "s|- mica-prod\.localtest\.me|- ${APP_HOST}|g" \
    "s|host: .*|host: ${APP_HOST}|g"
  sed_inplace "k8s/overlays/testing/kustomization.yaml" \
    "s|^namespace: .*|namespace: ${TESTING_NAMESPACE}|g" \
    "s|- host: .*|- host: ${APP_TEST_HOST}|g"
  sed_inplace "k8s/overlays/production/kustomization.yaml" \
    "s|^namespace: .*|namespace: ${PRODUCTION_NAMESPACE}|g"
  sed_inplace "k8s/infra/mlflow.yaml" "s|- host: .*|- host: ${MLFLOW_HOST}|g"
  sed_inplace "k8s/infra/argocd-ingress.yaml" "s|- host: .*|- host: ${ARGOCD_HOST}|g"

  # Dry-run Kustomize rendering to catch any YAML syntax issues immediately.
  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/testing >/dev/null
    kubectl kustomize k8s/overlays/production >/dev/null
    echo "[configure_env] Verified Kustomize overlays (testing & production) render cleanly."
  fi
}

# ==============================================================================
# 3. Push Variables & Secrets to GitHub Actions (`gh` CLI)
# ==============================================================================
# Pushes the 8 MLOps repository variables and Docker Hub credentials to GitHub Actions via `gh`.
sync_github_secrets() {
  load_project_env
  if ! command -v gh >/dev/null 2>&1; then
    echo "[configure_env] ERROR: GitHub CLI (gh) is not installed." >&2
    exit 1
  fi

  echo "[configure_env] Syncing variables and secrets to GitHub repository ${GITHUB_REPO}..."
  local var_name
  for var_name in GITOPS_BRANCH IMAGE_NAME CLUSTER_NAME TESTING_NAMESPACE PRODUCTION_NAMESPACE MIN_R2 DRIFT_THRESHOLD DRIFT_WINDOW_SIZE DRIFT_MIN_SAMPLES DRIFT_LOOKBACK_DAYS MLFLOW_EXPERIMENT_NAME MLFLOW_MODEL_NAME; do
    gh variable set "${var_name}" --body "${!var_name}" --repo "${GITHUB_REPO}"
  done

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]]; then
    gh secret set DOCKERHUB_USERNAME --body "${DOCKERHUB_USERNAME}" --repo "${GITHUB_REPO}"
  fi
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    gh secret set DOCKERHUB_TOKEN --body "${DOCKERHUB_TOKEN}" --repo "${GITHUB_REPO}"
    echo "[configure_env] Synced DOCKERHUB_USERNAME, DOCKERHUB_TOKEN, and 9 variables to ${GITHUB_REPO}."
  else
    echo "[configure_env] Note: DOCKERHUB_TOKEN is empty in .env; skipped secret update."
  fi

  # Sync `GH_PAT` so GitHub Actions `select-runner` can query self-hosted KinD runner status without HTTP 403.
  local gh_pat="${GITHUB_PAT:-${GH_PAT:-}}"
  [[ -z "${gh_pat}" ]] && gh_pat=$(gh auth token 2>/dev/null || echo "")
  if [[ -n "${gh_pat}" ]]; then
    gh secret set GH_PAT --body "${gh_pat}" --repo "${GITHUB_REPO}"
    echo "[configure_env] Synced GH_PAT secret for self-hosted KinD runner auto-detection."
  fi
}

# ==============================================================================
# 4. Apply GitHub Repository Rulesets (`main` PR-gated + `gitops` automated)
# ==============================================================================
# Idempotently creates/updates `main` (PR + WF1 status check) and `gitops` (no force-push/delete) rulesets.
sync_github_rules() {
  local enforcement="${1:-active}"
  load_project_env
  if ! command -v gh >/dev/null 2>&1; then
    echo "[configure_env] ERROR: GitHub CLI (gh) is not installed." >&2
    exit 1
  fi

  # Ensure `origin/${GITOPS_BRANCH}` exists before attaching its protection ruleset.
  if ! git ls-remote --exit-code --heads origin "${GITOPS_BRANCH}" >/dev/null 2>&1; then
    echo "[configure_env] Creating remote '${GITOPS_BRANCH}' branch from HEAD..."
    git push origin "HEAD:refs/heads/${GITOPS_BRANCH}"
  fi

  local existing_json main_id gitops_id
  existing_json=$(gh api "repos/${GITHUB_REPO}/rulesets" 2>/dev/null || echo "[]")
  main_id=$(python3 -c 'import json,sys; print(next((str(r["id"]) for r in json.loads(sys.argv[1]) if r.get("name")=="donegal-mica-main-protection"), ""))' "${existing_json}")
  gitops_id=$(python3 -c 'import json,sys; print(next((str(r["id"]) for r in json.loads(sys.argv[1]) if r.get("name")=="donegal-mica-gitops-protection"), ""))' "${existing_json}")

  local main_method="POST" main_endpoint="repos/${GITHUB_REPO}/rulesets"
  [[ -n "${main_id}" ]] && { main_method="PUT"; main_endpoint="repos/${GITHUB_REPO}/rulesets/${main_id}"; }
  gh api -X "${main_method}" "${main_endpoint}" --input - >/dev/null <<EOF
{
  "name": "donegal-mica-main-protection",
  "target": "branch",
  "enforcement": "${enforcement}",
  "conditions": { "ref_name": { "include": ["refs/heads/${GIT_BRANCH}"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": false,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": false
      }
    },
    {
      "type": "required_status_checks",
      "parameters": {
        "strict_required_status_checks_policy": false,
        "required_status_checks": [
          { "context": "Generate, Clean, Validate & Test via Makefile" }
        ]
      }
    }
  ]
}
EOF

  local gitops_method="POST" gitops_endpoint="repos/${GITHUB_REPO}/rulesets"
  [[ -n "${gitops_id}" ]] && { gitops_method="PUT"; gitops_endpoint="repos/${GITHUB_REPO}/rulesets/${gitops_id}"; }
  gh api -X "${gitops_method}" "${gitops_endpoint}" --input - >/dev/null <<EOF
{
  "name": "donegal-mica-gitops-protection",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["refs/heads/${GITOPS_BRANCH}"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" }
  ]
}
EOF

  echo "[configure_env] Updated GitHub Ruleset on ${GITHUB_REPO}: '${GIT_BRANCH}' enforcement='${enforcement}' ('${GITOPS_BRANCH}' force-push/delete blocked)."
}

# ==============================================================================
# 5. CLI Mode Dispatcher
# ==============================================================================
case "${ACTION}" in
  init)                   init_env; check_env ;;
  check|status)           check_env ;;
  sync|configure)         init_env; sync_manifests; check_env ;;
  github-secrets|secrets) sync_github_secrets ;;
  github-rules|rules)     sync_github_rules "${2:-active}" ;;
  github-rules-off)       sync_github_rules "disabled" ;;
  *)
    echo "Usage: bash scripts/configure_env.sh {init|check|configure|github-secrets|github-rules|github-rules-off}"
    exit 1
    ;;
esac
