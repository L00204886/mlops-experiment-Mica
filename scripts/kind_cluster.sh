#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# 3-Node KinD Cluster, Trusted TLS (:443) & In-Cluster Runner Manager
# (scripts/kind_cluster.sh)
# ==============================================================================
# Bootstraps and manages the local 3-node KinD Kubernetes environment:
#   1. Provisions 1 control-plane (:80/:443) + 2 serving-worker nodes.
#   2. Generates trusted `*.localtest.me` HTTPS certs (`mkcert`) across namespaces.
#   3. Pins NGINX Ingress Controller onto `control-plane` (`ingress-ready=true`).
#   4. Deploys MLflow, Prometheus, Grafana, ArgoCD GitOps & the KinD Runner pod.
#   5. Runs initial MLflow training + 5-check `testing` gate -> `production`.
#
# Subcommands:
#   up | deploy | bootstrap : Create/verify cluster, TLS, infra, testing & prod
#   recreate | reset        : Delete existing cluster and rebuild from scratch
#   start                   : Resume stopped KinD Docker containers cleanly
#   stop                    : Pause KinD containers without deleting cluster state
#   delete | clean          : Destroy the KinD cluster completely
#   tls | certs             : Regenerate/sync `localtest-tls` certs & keychain
#   register-runner         : Mint a GitHub runner token & deploy runner pod
# ==============================================================================

# Fail fast on command errors (-e), unset variables (-u), or broken pipes.
set -euo pipefail

# Always run from the repo root regardless of caller working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"
load_project_env

ACTION="${1:-up}"
# Official KinD-specific NGINX Ingress manifest (preconfigured for hostPort 80/443).
INGRESS_NGINX_MANIFEST="https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml"
CLUSTER_NAMESPACES=("ingress-nginx" "mlops-infra" "argocd" "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}")

# ==============================================================================
# 1. Small Reusable Helpers
# ==============================================================================
# Lists Docker container names belonging to `CLUSTER_NAME` (empty when cluster is absent).
get_cluster_nodes() {
  kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null || true
}

# Idempotent namespace creation (`--dry-run=client | apply` avoids AlreadyExists errors).
ensure_namespaces() {
  local ns
  for ns in "$@"; do
    kubectl create namespace "${ns}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  done
}

# Blocks until a Deployment's pods pass Kubernetes readiness probes within `timeout`.
wait_rollout() {
  local ns="$1" deploy="$2" timeout="${3:-120s}"
  kubectl rollout status "deployment/${deploy}" -n "${ns}" --timeout="${timeout}"
}

# Poll an HTTPS endpoint (`default: /health/deep`) to verify NGINX TLS routing and backend readiness.
wait_https_health() {
  local host="$1" path="${2:-/health/deep}"
  for _ in {1..15}; do
    curl -kfsS "https://${host}${path}" >/dev/null 2>&1 && return 0
    sleep 2
  done
}

# ==============================================================================
# 2. Trusted Local HTTPS (:443) Certificates (`mkcert`)
# ==============================================================================
# Mints `*.localtest.me` certificates via `mkcert`, trusts the local CA, and syncs `localtest-tls` across namespaces.
setup_tls_certificates() {
  echo "[kind_cluster:tls] Setting up trusted TLS certificates for https://*.localtest.me (port 443)..."
  mkdir -p certs
  local cert_file="certs/localtest.crt"
  local key_file="certs/localtest.key"
  local ca_file="certs/rootCA.pem"

  if ! command -v mkcert >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
    HOMEBREW_NO_AUTO_UPDATE=1 brew install mkcert >/dev/null 2>&1 || true
  fi
  if ! command -v mkcert >/dev/null 2>&1; then
    echo "[kind_cluster:tls] Error: 'mkcert' is required. Install via 'brew install mkcert'." >&2
    exit 1
  fi

  # Skip regeneration if certs already exist so existing browser/keychain trust stays intact.
  if [[ ! -f "${cert_file}" ]] || [[ ! -f "${key_file}" ]]; then
    # CAROOT keeps the local Root CA self-contained inside `./certs`.
    CAROOT="${PWD}/certs" mkcert \
      -cert-file "${cert_file}" -key-file "${key_file}" \
      "*.localtest.me" "localtest.me" \
      "${APP_TEST_HOST}" "${APP_HOST}" "${ARGOCD_HOST}" \
      "${MLFLOW_HOST}" "${GRAFANA_HOST}" "${PROMETHEUS_HOST}" \
      "localhost" "127.0.0.1" >/dev/null 2>&1

    # Trust the Root CA in the macOS login keychain without requiring `sudo`.
    if [[ -f "${ca_file}" ]] && command -v security >/dev/null 2>&1; then
      security add-trusted-cert -r trustRoot -k "${HOME}/Library/Keychains/login.keychain-db" "${ca_file}" >/dev/null 2>&1 || true
    fi
  fi

  # Distribute `localtest-tls` to every namespace that owns an Ingress resource.
  if is_k8s_cluster_reachable; then
    ensure_namespaces "${CLUSTER_NAMESPACES[@]}"
    local ns
    for ns in "${CLUSTER_NAMESPACES[@]}"; do
      kubectl create secret tls "${TLS_SECRET_NAME}" \
        --cert="${cert_file}" --key="${key_file}" -n "${ns}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    done
    echo "[kind_cluster:tls] Synced TLS secret '${TLS_SECRET_NAME}' across all namespaces."
  fi
}

# ==============================================================================
# 3. GitHub Credentials (ArgoCD + Simulator) & Self-Hosted KinD Runner
# ==============================================================================
# Injects GitHub credentials into the cluster:
#   - `github-repo-creds` (argocd): lets ArgoCD poll/sync the Git repository.
#   - `github-ops-secret` (testing/prod): lets the `/monitor` Simulator commit tags & dispatch CI.
configure_argocd_repo_secret() {
  local gh_pat="${GITHUB_TOKEN:-}"
  if [[ -z "${gh_pat}" ]] && command -v gh >/dev/null 2>&1; then
    gh_pat=$(gh auth token 2>/dev/null || echo "")
  fi
  [[ -z "${gh_pat}" ]] && return 0

  cat <<EOF | kubectl apply -f - >/dev/null
apiVersion: v1
kind: Secret
metadata:
  name: github-repo-creds
  namespace: argocd
  labels:
    argocd.argoproj.io/secret-type: repository
stringData:
  type: git
  url: https://github.com/${GITHUB_REPO}.git
  username: ${GITHUB_USER}
  password: ${gh_pat}
EOF
  local ns
  for ns in "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}"; do
    kubectl create secret generic github-ops-secret -n "${ns}" \
      --from-literal=GITHUB_PAT="${gh_pat}" \
      --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  done
}

# Mints a short-lived runner registration token via `gh api` and deploys `github-runner.yaml`.
# If `gh` is unauthenticated, Workflows 2 & 4 automatically fall back to `ubuntu-latest`.
register_in_cluster_runner() {
  ensure_namespaces "mlops-infra"
  if command -v gh >/dev/null 2>&1; then
    local reg_token
    reg_token=$(gh api -X POST "repos/${GITHUB_REPO}/actions/runners/registration-token" --jq '.token' 2>/dev/null || echo "")
    if [[ -n "${reg_token}" ]]; then
      kubectl create secret generic github-runner-secret -n mlops-infra \
        --from-literal=RUNNER_TOKEN="${reg_token}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
      kubectl apply -f k8s/infra/github-runner.yaml
      kubectl rollout restart deployment/github-actions-runner -n mlops-infra >/dev/null 2>&1 || true
      echo "[kind_cluster:runner] In-cluster GitHub Actions runner deployed (labels: ${RUNNER_LABELS})."
      return 0
    fi
  fi
  echo "[kind_cluster:runner] Note: Could not mint runner token via gh CLI; workflows will fall back to ubuntu-latest."
}

# ==============================================================================
# 4. Focused Bootstrap Steps for `up_cluster`
# ==============================================================================
# Creates (or upgrades) the 3-node KinD cluster with host ports 80/443 mapped to `control-plane`.
ensure_cluster_topology() {
  # Recreate an older cluster if it lacks 3 nodes or host port 443 mapping.
  if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    local node_count has_443
    node_count=$(get_cluster_nodes | wc -l | tr -d ' ')
    has_443=$(docker port "${CLUSTER_NAME}-control-plane" 2>/dev/null | grep -c ":443$" || true)
    if [[ "${node_count}" -lt 3 ]] || [[ "${has_443}" -eq 0 ]]; then
      echo "[kind_cluster] Recreating '${CLUSTER_NAME}' to apply 3-node + port 443 topology..."
      kind delete cluster --name "${CLUSTER_NAME}"
    fi
  fi

  if ! kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    echo "[kind_cluster] Creating 3-node KinD cluster '${CLUSTER_NAME}'..."
    kind create cluster --config kind-config.yaml
  fi
  ensure_namespaces "${CLUSTER_NAMESPACES[@]}"
}

# Builds the serving image with fresh `model_metadata.json` and pre-loads active + overlay tags into KinD nodes.
preload_cluster_images() {
  sync_mlflow_metadata
  docker build -f docker/Dockerfile -t "${IMAGE_NAME}:${IMAGE_TAG}" -t "${IMAGE_NAME}:latest" . >/dev/null

  # Pre-load both IMAGE_TAG and existing Kustomize `newTag` values so pods never hit ImagePullBackOff.
  local kfile ktag
  for kfile in k8s/overlays/testing/kustomization.yaml k8s/overlays/production/kustomization.yaml; do
    [[ -f "${kfile}" ]] || continue
    ktag=$(grep -E 'newTag:' "${kfile}" | head -n 1 | awk '{print $2}' | tr -d '"' || true)
    if [[ -n "${ktag}" ]] && [[ "${ktag}" != "${IMAGE_TAG}" ]]; then
      docker tag "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${ktag}"
      kind load docker-image "${IMAGE_NAME}:${ktag}" --name "${CLUSTER_NAME}"
    fi
  done
  kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
}

# Installs NGINX Ingress on `control-plane` and configures the ArgoCD server + repository credentials.
install_ingress_and_argocd() {
  # Pin NGINX Ingress Controller to `control-plane` (`ingress-ready=true`), where host ports 80/443 live.
  echo "[kind_cluster] Installing/verifying NGINX Ingress Controller on control-plane..."
  kubectl apply -f "${INGRESS_NGINX_MANIFEST}" >/dev/null
  kubectl patch deployment ingress-nginx-controller -n ingress-nginx --type merge \
    -p '{"spec":{"template":{"spec":{"nodeSelector":{"kubernetes.io/os":"linux","ingress-ready":"true"}}}}}' >/dev/null
  wait_rollout "ingress-nginx" "ingress-nginx-controller" "180s"

  if [[ "${INSTALL_ARGOCD}" == "true" ]]; then
    echo "[kind_cluster] Configuring ArgoCD GitOps (https://${ARGOCD_HOST})..."
    kubectl apply -n argocd --server-side --force-conflicts \
      -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml >/dev/null
    # Edge TLS terminates at NGINX Ingress (:443), so ArgoCD runs HTTP internally to avoid redirect loops.
    kubectl patch configmap argocd-cmd-params-cm -n argocd --type merge -p '{"data":{"server.insecure":"true"}}' >/dev/null
    wait_rollout "argocd" "argocd-server" "180s"
    configure_argocd_repo_secret
    kubectl apply -f k8s/infra/argocd-ingress.yaml
  fi
}

# Deploys `mlops-infra`, trains `@testing` over verified HTTPS, bakes & validates `testing`, and promotes `production`.
bootstrap_and_promote() {
  echo "[kind_cluster] Applying infrastructure (MLflow, Prometheus, Grafana)..."
  kubectl apply -k k8s/infra
  [[ "${INSTALL_RUNNER}" == "true" ]] && register_in_cluster_runner

  wait_rollout "mlops-infra" "mlflow-tracking" "120s"
  wait_https_health "${MLFLOW_HOST}" "/health"

  # Register `@testing` in the live cluster MLflow over CA-verified HTTPS, then bake aligned metadata into KinD images.
  MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" bash scripts/pipeline.sh train
  preload_cluster_images

  kubectl apply -k k8s/overlays/testing
  kubectl rollout restart deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" >/dev/null 2>&1 || true
  wait_rollout "${TESTING_NAMESPACE}" "donegal-mica-api" "120s"
  wait_https_health "${APP_TEST_HOST}"

  MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" bash scripts/pipeline.sh validate-testing

  echo "[kind_cluster] Promoting validated deployment to '${PRODUCTION_NAMESPACE}' (https://${APP_HOST})..."
  kubectl apply -k k8s/overlays/production
  kubectl rollout restart deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" >/dev/null 2>&1 || true
  [[ "${INSTALL_ARGOCD}" == "true" ]] && kubectl apply -f k8s/argocd-app.yaml
  wait_rollout "${PRODUCTION_NAMESPACE}" "donegal-mica-api" "120s"
  wait_https_health "${APP_HOST}"
  bash scripts/k8s_status.sh all
}

# End-to-end `make kind-up` orchestrator: manifests -> cluster -> TLS -> Ingress/ArgoCD -> MLflow train & rollout.
up_cluster() {
  bash scripts/configure_env.sh configure >/dev/null
  ensure_cluster_topology
  setup_tls_certificates
  install_ingress_and_argocd
  bootstrap_and_promote
}

# ==============================================================================
# 5. Cluster Power Management & CLI Dispatcher
# ==============================================================================
# Stop workers before control-plane so Kubernetes workloads drain cleanly.
stop_cluster() {
  local nodes node
  nodes=$(get_cluster_nodes)
  [[ -z "${nodes}" ]] && { echo "[kind_cluster] Cluster '${CLUSTER_NAME}' does not exist."; exit 0; }
  for node in $(echo "${nodes}" | grep "worker" || true) $(echo "${nodes}" | grep "control-plane" || true); do
    docker stop "${node}" >/dev/null && echo "  - Stopped ${node}"
  done
}

# Start control-plane before workers (or bootstrap via `up_cluster` if cluster is absent).
start_cluster() {
  local nodes node
  nodes=$(get_cluster_nodes)
  [[ -z "${nodes}" ]] && { up_cluster; exit 0; }
  for node in $(echo "${nodes}" | grep "control-plane" || true) $(echo "${nodes}" | grep "worker" || true); do
    docker start "${node}" >/dev/null && echo "  - Started ${node}"
  done
  kubectl config use-context "kind-${CLUSTER_NAME}" >/dev/null 2>&1 || true
  for _ in {1..30}; do kubectl get nodes >/dev/null 2>&1 && break; sleep 2; done
  kubectl wait --for=condition=Ready nodes --all --timeout=120s
  wait_rollout "ingress-nginx" "ingress-nginx-controller" "120s" || true
  wait_rollout "mlops-infra" "mlflow-tracking" "120s" || true
  wait_rollout "${TESTING_NAMESPACE}" "donegal-mica-api" "120s" || true
  wait_rollout "${PRODUCTION_NAMESPACE}" "donegal-mica-api" "120s" || true
  bash scripts/k8s_status.sh info
}

# Deletes the KinD cluster if it currently exists.
delete_cluster() {
  if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    kind delete cluster --name "${CLUSTER_NAME}"
  fi
}

case "${ACTION}" in
  up|deploy|bootstrap) up_cluster ;;
  recreate|reset)      delete_cluster; up_cluster ;;
  start)               start_cluster ;;
  stop)                stop_cluster ;;
  delete|clean)        delete_cluster ;;
  tls|certs)           setup_tls_certificates ;;
  register-runner)     register_in_cluster_runner ;;
  *)
    echo "Usage: bash scripts/kind_cluster.sh {up|recreate|start|stop|delete|tls|register-runner}"
    exit 1
    ;;
esac
