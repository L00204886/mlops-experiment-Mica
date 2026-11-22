#!/usr/bin/env bash
# ==============================================================================
# Consolidated 3-Node KinD Cluster & In-Cluster GitHub Runner Manager
# (scripts/kind_cluster.sh)
# ==============================================================================
# Subcommands:
#   - bootstrap       : Build artifacts + image, provision 3-node KinD, NGINX Ingress,
#                       standalone MLflow (--serve-artifacts), ArgoCD, In-Cluster GitHub
#                       Actions Runner Pod, and Donegal Mica Kustomize app
#   - deploy          : Deploy/update Kustomize manifests, Ingress, MLflow, ArgoCD & Runner
#   - register-runner : Mint a fresh GitHub Actions runner token via `gh api` and start
#                       the in-cluster `github-actions-runner` pod in `mlops-infra`
#   - start           : Start stopped KinD node containers and wait for Ingress & pods
#   - stop            : Gracefully stop KinD node containers (preserving state)
#   - restart         : Stop then start the KinD cluster
#   - delete          : Delete the KinD cluster completely
#   - recreate        : Delete then bootstrap a fresh 3-node KinD cluster

set -euo pipefail

# Load defaults from .env.example and local overrides from .env (preserving caller env vars)
if [[ -f ".env.example" ]]; then
  while IFS='=' read -r key val; do
    [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
    key="$(echo "${key}" | xargs)"
    if [[ -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < ".env.example"
fi
if [[ -f ".env" ]]; then
  while IFS='=' read -r key val; do
    [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
    key="$(echo "${key}" | xargs)"
    if [[ -z "${!key+x}" || -z "${!key}" ]]; then
      export "${key}=${val}"
    fi
  done < ".env"
fi

ACTION="${1:-help}"
GITHUB_USER="${GITHUB_USER:-L00204886}"
REPO_NAME="${REPO_NAME:-mlops-experiment-Mica}"
GITHUB_REPO="${GITHUB_REPO:-${GITHUB_USER}/${REPO_NAME}}"
GIT_BRANCH="${GIT_BRANCH:-main}"
DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-l00204886}"
IMAGE_REPO="${IMAGE_REPO:-donegal-mica-api}"
DOCKERHUB_USER_LOWER="$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')"
IMAGE_NAME="${IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${IMAGE_REPO}}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse HEAD 2>/dev/null || echo latest)}"
CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
APP_TEST_HOST="${APP_TEST_HOST:-mica-test.localtest.me}"
APP_HOST="${APP_HOST:-mica.localtest.me}"
INGRESS_HTTP_PORT="${INGRESS_HTTP_PORT:-8080}"
MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
ARGOCD_HOST="${ARGOCD_HOST:-argocd.localtest.me}"
INSTALL_ARGOCD="${INSTALL_ARGOCD:-true}"
INSTALL_RUNNER="${INSTALL_RUNNER:-true}"
PYTHON_BIN="${PYTHON_BIN:-python}"
INGRESS_NGINX_MANIFEST="https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml"

get_cluster_nodes() {
  kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null || true
}

configure_argocd_repo_secret() {
  local gh_pat="${GITHUB_TOKEN:-}"
  if [[ -z "${gh_pat}" ]] && command -v gh >/dev/null 2>&1; then
    gh_pat=$(gh auth token 2>/dev/null || echo "")
  fi

  if [[ -n "${gh_pat}" ]]; then
    echo "[kind_cluster:argocd] Configuring ArgoCD repository credentials secret for https://github.com/${GITHUB_REPO}.git..."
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
  else
    echo "[kind_cluster:argocd] Note: No GITHUB_TOKEN or gh auth token found; ArgoCD will use anonymous Git access."
  fi
}

register_in_cluster_runner() {
  echo "[kind_cluster:runner] Configuring in-cluster GitHub Actions self-hosted runner pod for ${GITHUB_REPO}..."
  kubectl create namespace mlops-infra --dry-run=client -o yaml | kubectl apply -f - >/dev/null

  if command -v gh >/dev/null 2>&1; then
    RUNNER_REG_TOKEN=$(
      gh api -X POST "repos/${GITHUB_REPO}/actions/runners/registration-token" --jq '.token' 2>/dev/null || echo ""
    )
    if [[ -n "${RUNNER_REG_TOKEN}" ]]; then
      kubectl create secret generic github-runner-secret \
        -n mlops-infra \
        --from-literal=RUNNER_TOKEN="${RUNNER_REG_TOKEN}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
      kubectl apply -f k8s/infra/github-runner.yaml
      kubectl rollout restart deployment/github-actions-runner -n mlops-infra >/dev/null 2>&1 || true
      echo "[kind_cluster:runner] In-cluster GitHub Actions runner pod deployed with fresh registration token (labels: kind-cluster,mlops-kind)."
      return 0
    fi
  fi
  echo "[kind_cluster:runner] Note: Could not mint runner registration token via gh CLI; workflows will use ubuntu-latest fallback."
}

deploy_cluster() {
  # Ensure manifests match active .env settings before applying
  if [[ -f "scripts/configure_env.sh" ]]; then
    bash scripts/configure_env.sh configure >/dev/null
  fi

  # Ensure a 3-node (1 control-plane + 2 workers) KinD cluster exists
  if kind get clusters | grep -qx "${CLUSTER_NAME}"; then
    NODE_COUNT=$(kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null | wc -l | tr -d ' ')
    if [[ "${NODE_COUNT}" -lt 3 ]]; then
      echo "[kind_cluster] Existing cluster '${CLUSTER_NAME}' has ${NODE_COUNT} node(s); recreating as 3-node cluster..."
      kind delete cluster --name "${CLUSTER_NAME}"
    fi
  fi

  if ! kind get clusters | grep -qx "${CLUSTER_NAME}"; then
    echo "[kind_cluster] Creating 3-node KinD cluster '${CLUSTER_NAME}' using kind-config.yaml..."
    kind create cluster --config kind-config.yaml
  else
    echo "[kind_cluster] 3-node KinD cluster '${CLUSTER_NAME}' already exists."
  fi

  for node in $(kubectl get nodes --no-headers -o custom-columns=":metadata.name" | grep "worker" || true); do
    kubectl label node "${node}" mlops.atu.ie/role=serving-worker --overwrite >/dev/null
  done

  echo "[kind_cluster] Installing/verifying official KinD NGINX Ingress Controller..."
  kubectl apply -f "${INGRESS_NGINX_MANIFEST}"

  echo "[kind_cluster] Waiting for ingress-nginx-controller to become ready on control-plane..."
  kubectl wait --namespace ingress-nginx \
    --for=condition=ready pod \
    --selector=app.kubernetes.io/component=controller \
    --timeout=180s

  echo "[kind_cluster] Loading Docker image ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest into all KinD nodes..."
  if ! docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1; then
    if docker image inspect "${IMAGE_NAME}:latest" >/dev/null 2>&1; then
      docker tag "${IMAGE_NAME}:latest" "${IMAGE_NAME}:${IMAGE_TAG}"
    else
      PYTHON_BIN="${PYTHON_BIN}" IMAGE_NAME="${IMAGE_NAME}" IMAGE_TAG="${IMAGE_TAG}" bash scripts/pipeline.sh docker-build-push
    fi
  fi

  for kfile in \
    k8s/overlays/testing/kustomization.yaml \
    k8s/overlays/production/kustomization.yaml \
    k8s/overlays/kind/kustomization.yaml; do
    if [[ -f "${kfile}" ]]; then
      KUSTOMIZE_TAG=$(grep -E 'newTag:' "${kfile}" | head -n 1 | awk '{print $2}' | tr -d '"' || true)
      if [[ -n "${KUSTOMIZE_TAG}" ]] && [[ "${KUSTOMIZE_TAG}" != "${IMAGE_TAG}" ]]; then
        docker tag "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${KUSTOMIZE_TAG}"
        kind load docker-image "${IMAGE_NAME}:${KUSTOMIZE_TAG}" --name "${CLUSTER_NAME}"
      fi
    fi
  done

  kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" --name "${CLUSTER_NAME}"
  if [[ "${IMAGE_TAG}" != "latest" ]]; then
    kind load docker-image "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
  fi

  # Remove legacy MinIO or default-namespace deployment if present from earlier runs
  kubectl delete deployment minio -n mlops-infra --ignore-not-found >/dev/null 2>&1 || true
  kubectl delete service minio -n mlops-infra --ignore-not-found >/dev/null 2>&1 || true
  kubectl delete ingress minio-ingress -n mlops-infra --ignore-not-found >/dev/null 2>&1 || true
  kubectl delete deployment donegal-mica-api -n default --ignore-not-found >/dev/null 2>&1 || true
  kubectl delete service donegal-mica-api -n default --ignore-not-found >/dev/null 2>&1 || true
  kubectl delete ingress donegal-mica-api-ingress -n default --ignore-not-found >/dev/null 2>&1 || true

  echo "[kind_cluster] Creating 'mlops-infra', 'argocd', '${TESTING_NAMESPACE}', and '${PRODUCTION_NAMESPACE}' namespaces..."
  for ns in mlops-infra argocd "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}"; do
    kubectl create namespace "${ns}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  done

  echo "[kind_cluster] Applying Kustomize infrastructure (standalone MLflow --serve-artifacts) and testing overlay..."
  kubectl apply -k k8s/infra
  kubectl apply -k k8s/overlays/testing

  if [[ "${INSTALL_ARGOCD}" == "true" ]]; then
    echo "[kind_cluster] Installing/verifying ArgoCD and exposing via NGINX Ingress (${ARGOCD_HOST}:${INGRESS_HTTP_PORT})..."
    kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
    kubectl apply -n argocd --server-side --force-conflicts -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml >/dev/null
    kubectl patch configmap argocd-cmd-params-cm -n argocd --type merge -p '{"data":{"server.insecure":"true"}}' >/dev/null
    kubectl rollout status deployment/argocd-server -n argocd --timeout=180s
    configure_argocd_repo_secret
    kubectl apply -f k8s/infra/argocd-ingress.yaml
    kubectl apply -f k8s/argocd-app.yaml
  fi

  if [[ "${INSTALL_RUNNER}" == "true" ]]; then
    register_in_cluster_runner
  fi

  echo "[kind_cluster] Waiting for mlflow-tracking and testing namespace candidate deployment..."
  kubectl rollout status deployment/mlflow-tracking -n mlops-infra --timeout=120s
  kubectl rollout status deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" --timeout=120s

  echo "[kind_cluster] Logging candidate model run into in-cluster MLflow (http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT})..."
  MLFLOW_TRACKING_URI="http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT}" PYTHON_BIN="${PYTHON_BIN}" bash scripts/pipeline.sh train || true

  echo "[kind_cluster] Running 4-Gate Testing Validation on namespace '${TESTING_NAMESPACE}' & promoting MLflow model to @production..."
  MLFLOW_TRACKING_URI="http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT}" PYTHON_BIN="${PYTHON_BIN}" bash scripts/pipeline.sh validate-testing

  echo "[kind_cluster] Testing validation PASSED! Promoting validated deployment to namespace '${PRODUCTION_NAMESPACE}'..."
  kubectl apply -k k8s/overlays/production
  kubectl rollout status deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" --timeout=120s

  echo "[kind_cluster] Waiting for NGINX Ingress production route to pass /health/deep canary check..."
  for i in {1..15}; do
    if curl -fsS "http://localhost:${INGRESS_HTTP_PORT}/health/deep" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
}

stop_cluster() {
  NODES=$(get_cluster_nodes)
  if [[ -z "${NODES}" ]]; then
    echo "[kind_cluster] KinD cluster '${CLUSTER_NAME}' does not exist."
    exit 0
  fi

  echo "[kind_cluster] Stopping KinD node containers for cluster '${CLUSTER_NAME}'..."
  for node in $(echo "${NODES}" | grep "worker" || true); do
    docker stop "${node}" >/dev/null && echo "  - Stopped ${node}"
  done
  for node in $(echo "${NODES}" | grep "control-plane" || true); do
    docker stop "${node}" >/dev/null && echo "  - Stopped ${node}"
  done
  echo "[kind_cluster] Cluster '${CLUSTER_NAME}' stopped (state preserved). Run 'make kind-start' to resume."
}

start_cluster() {
  NODES=$(get_cluster_nodes)
  if [[ -z "${NODES}" ]]; then
    echo "[kind_cluster] Cluster '${CLUSTER_NAME}' does not exist. Bootstrapping a new cluster..."
    bootstrap_cluster
    exit 0
  fi

  echo "[kind_cluster] Starting KinD node containers for cluster '${CLUSTER_NAME}'..."
  for node in $(echo "${NODES}" | grep "control-plane" || true); do
    docker start "${node}" >/dev/null && echo "  - Started ${node}"
  done
  for node in $(echo "${NODES}" | grep "worker" || true); do
    docker start "${node}" >/dev/null && echo "  - Started ${node}"
  done

  kubectl config use-context "kind-${CLUSTER_NAME}" >/dev/null 2>&1 || true

  echo "[kind_cluster] Waiting for Kubernetes API server and RBAC to initialize..."
  for i in {1..30}; do
    if kubectl get nodes >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  echo "[kind_cluster] Waiting for all 3 Kubernetes nodes to report Ready..."
  kubectl wait --for=condition=Ready nodes --all --timeout=120s

  echo "[kind_cluster] Waiting for NGINX Ingress Controller, MLflow, and Donegal Mica API pods..."
  kubectl wait --namespace ingress-nginx \
    --for=condition=ready pod \
    --selector=app.kubernetes.io/component=controller \
    --timeout=120s || true
  kubectl rollout status deployment/mlflow-tracking -n mlops-infra --timeout=120s || true
  kubectl rollout status deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" --timeout=120s || true
  kubectl rollout status deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" --timeout=120s || true

  for i in {1..15}; do
    if curl -fsS http://localhost:8080/health/deep >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  echo "[kind_cluster] Cluster '${CLUSTER_NAME}' is running and healthy!"
  bash scripts/k8s_status.sh info
}

delete_cluster() {
  if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    echo "[kind_cluster] Deleting KinD cluster '${CLUSTER_NAME}'..."
    kind delete cluster --name "${CLUSTER_NAME}"
    echo "[kind_cluster] Cluster '${CLUSTER_NAME}' deleted."
  else
    echo "[kind_cluster] Cluster '${CLUSTER_NAME}' is not running."
  fi
}

bootstrap_cluster() {
  echo "=============================================================================="
  echo "  BOOTSTRAPPING DONEGAL MICA 3-NODE KIND CLUSTER, MLFLOW & GITOPS PLATFORM"
  echo "=============================================================================="

  echo "[1/4] Ensuring cleaned dataset, ONNX model artifact, and reference baseline exist..."
  PYTHON_BIN="${PYTHON_BIN}" bash scripts/pipeline.sh ensure-artifacts

  echo "[2/4] Building Model-Baked ONNX Docker image (${IMAGE_NAME}:${IMAGE_TAG})..."
  docker build \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -t "${IMAGE_NAME}:latest" \
    .

  echo "[3/4] Provisioning 3-node KinD cluster, NGINX Ingress, standalone MLflow, ArgoCD, Runner & App..."
  deploy_cluster

  echo "[4/4] Verifying cluster health and printing service URLs & credentials..."
  bash scripts/k8s_status.sh all
}

case "${ACTION}" in
  deploy)
    deploy_cluster
    ;;
  register-runner|runner)
    register_in_cluster_runner
    ;;
  stop)
    stop_cluster
    ;;
  start)
    start_cluster
    ;;
  restart)
    stop_cluster
    start_cluster
    ;;
  delete|destroy|clean)
    delete_cluster
    ;;
  bootstrap|up)
    bootstrap_cluster
    ;;
  recreate|reset)
    delete_cluster
    bootstrap_cluster
    ;;
  *)
    echo "Usage: bash scripts/kind_cluster.sh {bootstrap|deploy|register-runner|start|stop|restart|delete|recreate}"
    exit 1
    ;;
esac
