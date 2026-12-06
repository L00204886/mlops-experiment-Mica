#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# 3-Node KinD Cluster, Trusted TLS (:443) & In-Cluster Runner Manager
# (scripts/kind_cluster.sh)
# ==============================================================================
# Purpose & Context:
#   Bootstraps and manages the local 3-node KinD Kubernetes environment (`control-plane`
#   hosting NGINX Ingress :80/:443 + `./.mlflow-data`, plus 2 `serving-worker` nodes):
#   1. Provisions topology, trusted `mkcert` `*.localtest.me` TLS certificates, and ArgoCD.
#   2. Deploys MLflow, Prometheus, Grafana (`k8s/infra`), isolated relay (`k8s/relay`),
#      and the self-hosted KinD GitHub Actions runner (`github-actions-runner`).
#   3. Hydrates Last Known Good `testing` + `production` containers (or trains cold bootstrap).
# Inputs:  Subcommand `$1` + `.env` configuration.
# Outputs: Running Kubernetes cluster configured for `https://*.localtest.me`.
# Dependencies: bash, docker, kind, kubectl, curl, python3, brew/mkcert, optional gh.
#
# Subcommands:
#   up | deploy | bootstrap : Create/verify cluster, TLS, infra, testing & prod
#   recreate | reset        : Delete existing cluster and rebuild from scratch (preserving .mlflow-data)
#   mlflow-reset            : Wipe .mlflow-data history and re-hydrate only the active @production model
#   start                   : Resume stopped KinD Docker containers cleanly
#   stop                    : Pause KinD containers without deleting cluster state
#   delete | clean          : Destroy the KinD cluster completely
#   tls | certs             : Regenerate/sync `localtest-tls` certs & keychain
#   register-runner         : Mint a GitHub runner token & deploy runner pod
#   relay-deploy            : Build `docker/Dockerfile.relay`, load into KinD, and roll out relay pod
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
CLUSTER_NAMESPACES=("ingress-nginx" "${INFRA_NAMESPACE}" "argocd" "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}")

# ==============================================================================
# 1. Small Reusable Helpers
# ==============================================================================
# Purpose: Lists Docker node names belonging to `${CLUSTER_NAME}` (empty when absent).
get_cluster_nodes() {
  kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null || true
}

# Purpose: Idempotently creates Kubernetes namespaces passed as positional args (`$@`).
ensure_namespaces() {
  local ns
  for ns in "$@"; do
    kubectl create namespace "${ns}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  done
}

# Purpose: Waits for a Deployment's pods to become Ready (`$1`=ns, `$2`=deploy, `$3`=timeout).
wait_rollout() {
  local ns="$1" deploy="$2" timeout="${3:-120s}"
  kubectl rollout status "deployment/${deploy}" -n "${ns}" --timeout="${timeout}"
}

# Purpose: Polls `https://${1}${2:-/health/deep}` up to 15x2s until Ingress TLS & backend respond 2xx.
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
# Purpose: Generates local `*.localtest.me` TLS certs (`mkcert`), trusts CA in macOS login
#          keychain without `sudo`, and syncs `${TLS_SECRET_NAME}` across cluster namespaces.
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
# 3. GitHub Credentials (ArgoCD + Grafana Relay) & Self-Hosted KinD Runner
# ==============================================================================
# Purpose: Injects Grafana admin password + GitHub credentials strictly into infra namespaces:
#   - `github-repo-creds` (`argocd`): lets ArgoCD poll/sync the Git repository.
#   - `github-ops-secret` (`mlops-infra`): lets `github-dispatch-relay` trigger Stage 2 CI.
configure_argocd_repo_secret() {
  ensure_namespaces "${INFRA_NAMESPACE}"
  kubectl create secret generic grafana-admin-secret -n "${INFRA_NAMESPACE}" \
    --from-literal=GRAFANA_ADMIN_USER="${GRAFANA_ADMIN_USER}" \
    --from-literal=GRAFANA_ADMIN_PASSWORD="${GRAFANA_ADMIN_PASSWORD}" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null

  local gh_pat="${GITHUB_PAT:-${GITHUB_TOKEN:-}}"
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
  kubectl create secret generic github-ops-secret -n "${INFRA_NAMESPACE}" \
    --from-literal=GITHUB_PAT="${gh_pat}" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null
}

# Purpose: Ensures `github-ops-secret` exists and deploys the self-healing `github-runner.yaml`
#          Deployment (where the `token-refresher` sidecar mints fresh 1h registration tokens on restart).
# Fallbacks: Logs notice and continues cleanly when `GITHUB_PAT` / `gh` is unavailable; CI falls back to `ubuntu-latest`.
register_in_cluster_runner() {
  ensure_namespaces "${INFRA_NAMESPACE}"
  if ! kubectl get secret github-ops-secret -n "${INFRA_NAMESPACE}" >/dev/null 2>&1; then
    configure_argocd_repo_secret
  fi
  if kubectl get secret github-ops-secret -n "${INFRA_NAMESPACE}" >/dev/null 2>&1; then
    # Remove any legacy static 1h registration token secret left behind by older bootstraps.
    kubectl delete secret github-runner-secret -n "${INFRA_NAMESPACE}" --ignore-not-found >/dev/null 2>&1 || true
    kubectl apply -f k8s/infra/github-runner.yaml
    kubectl rollout restart deployment/github-actions-runner -n "${INFRA_NAMESPACE}" >/dev/null 2>&1 || true
    echo "[kind_cluster:runner] Self-healing in-cluster GitHub Actions runner deployed (labels: ${RUNNER_LABELS})."
    return 0
  fi
  echo "[kind_cluster:runner] Note: Could not provision github-ops-secret (missing GITHUB_PAT/gh auth); workflows will fall back to ubuntu-latest."
}

# ==============================================================================
# 4. Focused Bootstrap Steps for `up_cluster`
# ==============================================================================
# Purpose: Ensures the 3-node + host port 443 KinD cluster topology and core namespaces exist.
ensure_cluster_topology() {
  # Recreate an older cluster if it lacks 3 nodes or host port 443 mapping.
  if kind_cluster_exists; then
    local node_count has_443
    node_count=$(get_cluster_nodes | wc -l | tr -d ' ')
    has_443=$(docker port "${CLUSTER_NAME}-control-plane" 2>/dev/null | grep -c ":443$" || true)
    if [[ "${node_count}" -lt 3 ]] || [[ "${has_443}" -eq 0 ]]; then
      echo "[kind_cluster] Recreating '${CLUSTER_NAME}' to apply 3-node + port 443 topology..."
      kind delete cluster --name "${CLUSTER_NAME}"
    fi
  fi

  if ! kind_cluster_exists; then
    mkdir -p .mlflow-data
    echo "[kind_cluster] Creating 3-node KinD cluster '${CLUSTER_NAME}' (persisting MLflow in ./.mlflow-data)..."
    kind create cluster --config kind-config.yaml
  fi
  ensure_namespaces "${CLUSTER_NAMESPACES[@]}"
}

# Purpose: Helper building the local serving image and pre-loading active overlay tags into KinD.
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

# Purpose: Installs KinD NGINX Ingress pinned to `control-plane` (`ingress-ready=true`)
#          and optionally configures ArgoCD with 15s GitOps polling (`timeout.reconciliation`).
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
    # Reconcile `origin/gitops` every 15s (instead of ArgoCD's 180s default) so local KinD syncs without webhooks.
    kubectl patch configmap argocd-cmd-params-cm -n argocd --type merge -p '{"data":{"server.insecure":"true"}}' >/dev/null
    kubectl patch configmap argocd-cm -n argocd --type merge -p '{"data":{"timeout.reconciliation":"15s"}}' >/dev/null
    wait_rollout "argocd" "argocd-server" "180s"
    configure_argocd_repo_secret
    kubectl apply -f k8s/infra/argocd-ingress.yaml
  fi
}

# Purpose: Reads the Last Known Good `newTag` from `origin/${GITOPS_BRANCH}:k8s/overlays/<env>/kustomization.yaml`.
# Args:    $1 - Target overlay environment (`testing` or `production`).
resolve_gitops_overlay_tag() {
  local env="${1:-production}" tag=""
  if git fetch origin "+refs/heads/${GITOPS_BRANCH}:refs/remotes/origin/${GITOPS_BRANCH}" >/dev/null 2>&1; then
    tag=$(git show "origin/${GITOPS_BRANCH}:k8s/overlays/${env}/kustomization.yaml" 2>/dev/null | awk '/newTag:/ {gsub(/"/, "", $2); print $2; exit}' || true)
  fi
  [[ "${tag}" == "latest" ]] && tag=""
  echo "${tag}"
}

# Purpose: Hydrates the deployed Last Known Good container into MLflow as a single rich run (`v1.2.N-gSHA`)
#          (or reuses `.mlflow-data` history if already present) and purges legacy `bootstrap-sync-*` runs.
align_mlflow_to_deployed_version() {
  ensure_venv_if_needed
  local py
  py=$(resolve_python)
  SSL_CERT_FILE="${PWD}/certs/rootCA.pem" MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" APP_HOST="${APP_HOST}" \
    "${py}" src/training/sync_mlflow.py || echo "[kind_cluster:mlflow] Note: MLflow version alignment skipped."
}

# Purpose: Builds `docker/Dockerfile.relay` (`v<RELAY_VERSION>-g<sha7>`) locally and loads into KinD.
build_and_load_relay_image() {
  local relay_ver="${RELAY_VERSION}"
  local relay_tag="${RELAY_IMAGE_TAG:-v${relay_ver}-g${SHORT_SHA}}"
  echo "[kind_cluster:relay] Building and loading ${RELAY_IMAGE_NAME}:${relay_tag}..."
  docker build --build-arg RELAY_VERSION="${relay_ver}" -f docker/Dockerfile.relay -t "${RELAY_IMAGE_NAME}:${relay_tag}" -t "${RELAY_IMAGE_NAME}:v${relay_ver}" . >/dev/null
  kind load docker-image "${RELAY_IMAGE_NAME}:${relay_tag}" "${RELAY_IMAGE_NAME}:v${relay_ver}" --name "${CLUSTER_NAME}" >/dev/null
}

# Purpose: Rebuilds local relay container image, deletes any legacy ConfigMap, applies `k8s/relay`,
#          pins the local tag on `Deployment/github-dispatch-relay`, and waits up to 120s for rollout.
deploy_relay() {
  local relay_ver="${RELAY_VERSION}"
  local relay_tag="${RELAY_IMAGE_TAG:-v${relay_ver}-g${SHORT_SHA}}"
  build_and_load_relay_image
  kubectl delete configmap github-dispatch-relay-script -n "${INFRA_NAMESPACE}" --ignore-not-found >/dev/null 2>&1 || true
  kubectl apply -k k8s/relay
  kubectl set image deployment/github-dispatch-relay github-dispatch-relay="${RELAY_IMAGE_NAME}:${relay_tag}" -n "${INFRA_NAMESPACE}" >/dev/null
  wait_rollout "${INFRA_NAMESPACE}" "github-dispatch-relay" "120s"
}

# Purpose: Applies `k8s/infra`, hydrates Last Known Good containers from `origin/gitops` via ArgoCD
#          (or runs local monotonic build + Stage 3 promotion if absent/regressed).
bootstrap_and_promote() {
  echo "[kind_cluster] Applying infrastructure (MLflow, Prometheus, Grafana)..."
  kubectl apply -k k8s/infra
  [[ "${INSTALL_RUNNER}" == "true" ]] && register_in_cluster_runner

  wait_rollout "${INFRA_NAMESPACE}" "mlflow-tracking" "120s"
  if [[ "${INSTALL_ARGOCD}" != "true" ]] || ! git cat-file -e "origin/${GITOPS_BRANCH}:k8s/relay/kustomization.yaml" >/dev/null 2>&1; then
    deploy_relay
  fi
  wait_https_health "${MLFLOW_HOST}" "/health"

  local last_good_prod last_good_test floor prod_ver=0
  last_good_prod=$(resolve_gitops_overlay_tag "production")
  last_good_test=$(resolve_gitops_overlay_tag "testing")
  floor=$(resolve_published_version_floor)
  if [[ "${last_good_prod}" =~ ^v[0-9]+\.[0-9]+\.([0-9]+) ]]; then
    prod_ver="${BASH_REMATCH[1]}"
  fi

  # Only reject `last_good_prod` if it reset all the way back to `v1.2.1` while higher versions exist
  # (allow normal `prod=N, test=N+1` while Stage 3 is testing a candidate).
  if [[ -n "${last_good_prod}" ]] && (( prod_ver <= 1 && floor > 1 )); then
    echo "[kind_cluster] Skipping regressed v1 tag '${last_good_prod}' on '${GITOPS_BRANCH}' (published floor=${floor}); building monotonic v${MAJOR_MINOR}.$((floor + 1))..."
    last_good_prod=""
  fi

  if [[ -n "${last_good_prod}" ]] && [[ "${INSTALL_ARGOCD}" == "true" ]] && \
     { docker image inspect "${IMAGE_NAME}:${last_good_prod}" >/dev/null 2>&1 || docker pull "${IMAGE_NAME}:${last_good_prod}" >/dev/null 2>&1; }; then
    echo "[kind_cluster] Found Last Known Good Container on '${GITOPS_BRANCH}': ${IMAGE_NAME}:${last_good_prod}"
    kind load docker-image "${IMAGE_NAME}:${last_good_prod}" --name "${CLUSTER_NAME}"
    if [[ -n "${last_good_test}" ]] && [[ "${last_good_test}" != "${last_good_prod}" ]] && \
       { docker image inspect "${IMAGE_NAME}:${last_good_test}" >/dev/null 2>&1 || docker pull "${IMAGE_NAME}:${last_good_test}" >/dev/null 2>&1; }; then
      kind load docker-image "${IMAGE_NAME}:${last_good_test}" --name "${CLUSTER_NAME}"
    fi

    kubectl apply -f k8s/argocd-app.yaml
    for _ in {1..30}; do
      kubectl get deployment donegal-mica-api -n "${PRODUCTION_NAMESPACE}" >/dev/null 2>&1 && \
      kubectl get deployment donegal-mica-api -n "${TESTING_NAMESPACE}" >/dev/null 2>&1 && break
      sleep 2
    done
    wait_rollout "${INFRA_NAMESPACE}" "github-dispatch-relay" "120s"
    wait_rollout "${TESTING_NAMESPACE}" "donegal-mica-api" "120s"
    wait_rollout "${PRODUCTION_NAMESPACE}" "donegal-mica-api" "120s"
    wait_https_health "${APP_TEST_HOST}"
    wait_https_health "${APP_HOST}"
    align_mlflow_to_deployed_version
    bash scripts/k8s_status.sh all
    return 0
  fi

  # Cold / Monotonic Recovery Bootstrap (when no non-regressed Last Known Good image exists yet)
  echo "[kind_cluster] Running monotonic local build & promotion (v${MAJOR_MINOR}.$((floor + 1)))..."
  MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" bash scripts/pipeline.sh train
  bash scripts/pipeline.sh docker-build-push

  bash scripts/pipeline.sh deploy-testing
  wait_https_health "${APP_TEST_HOST}"

  MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" bash scripts/pipeline.sh validate-testing

  echo "[kind_cluster] Promoting validated deployment to '${PRODUCTION_NAMESPACE}' (https://${APP_HOST})..."
  bash scripts/pipeline.sh promote-production
  [[ "${INSTALL_ARGOCD}" == "true" ]] && kubectl apply -f k8s/argocd-app.yaml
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

# Deletes the KinD cluster if it currently exists (preserving `.mlflow-data` on host).
delete_cluster() {
  if kind_cluster_exists; then
    # Snapshot in-pod `/mlflow` once if upgrading from an older pre-mount cluster without `.mlflow-data/mlflow.db`.
    if [[ ! -f ".mlflow-data/mlflow.db" ]] && is_k8s_cluster_reachable; then
      local mpod
      mpod=$(kubectl get pods -n mlops-infra -l app=mlflow-tracking -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
      if [[ -n "${mpod}" ]]; then
        mkdir -p .mlflow-data
        kubectl cp "mlops-infra/${mpod}:/mlflow/." .mlflow-data >/dev/null 2>&1 || true
      fi
    fi
    kind delete cluster --name "${CLUSTER_NAME}"
  fi
}

# Wipes `.mlflow-data` history cleanly (scaling MLflow to 0 first so SQLite closes) and re-hydrates `@production`.
reset_mlflow_history() {
  echo "[kind_cluster:mlflow] Resetting local MLflow storage (.mlflow-data)..."
  if is_k8s_cluster_reachable && kubectl get deployment mlflow-tracking -n mlops-infra >/dev/null 2>&1; then
    kubectl scale deployment/mlflow-tracking -n mlops-infra --replicas=0 >/dev/null
    kubectl wait --for=delete pod -l app=mlflow-tracking -n mlops-infra --timeout=30s >/dev/null 2>&1 || \
      kubectl delete pod -l app=mlflow-tracking -n mlops-infra --force --grace-period=0 >/dev/null 2>&1 || true
    rm -rf .mlflow-data
    mkdir -p .mlflow-data
    docker exec "${CLUSTER_NAME}-control-plane" sh -c "rm -rf /var/local-mlflow/*" >/dev/null 2>&1 || true
    kubectl scale deployment/mlflow-tracking -n mlops-infra --replicas=1 >/dev/null
    wait_rollout "mlops-infra" "mlflow-tracking" "120s"
    wait_https_health "${MLFLOW_HOST}" "/health"
    align_mlflow_to_deployed_version
  else
    rm -rf .mlflow-data
    mkdir -p .mlflow-data
  fi
}

case "${ACTION}" in
  up|deploy|bootstrap) up_cluster ;;
  recreate|reset)      delete_cluster; up_cluster ;;
  mlflow-reset)        reset_mlflow_history ;;
  start)               start_cluster ;;
  stop)                stop_cluster ;;
  delete|clean)        delete_cluster ;;
  tls|certs)           setup_tls_certificates ;;
  register-runner)     register_in_cluster_runner ;;
  relay-deploy)        deploy_relay ;;
  *)
    echo "Usage: bash scripts/kind_cluster.sh {up|recreate|mlflow-reset|start|stop|delete|tls|register-runner|relay-deploy}"
    exit 1
    ;;
esac
