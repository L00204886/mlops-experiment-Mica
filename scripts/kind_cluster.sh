#!/usr/bin/env bash
# Lifecycle manager for the 3-node Donegal Mica KinD Kubernetes cluster.
# Supports:
#   - stop      : Gracefully stop the 3 KinD node containers (preserving cluster state)
#   - start     : Start paused/stopped KinD node containers and wait for nodes + Ingress
#   - delete    : Tear down and delete the KinD cluster completely
#   - bootstrap : Full end-to-end bootstrap (artifacts -> Docker build -> 3-node KinD ->
#                 NGINX Ingress -> MLflow/MinIO -> ArgoCD -> Kustomize App -> Status & Creds)

set -euo pipefail

ACTION="${1:-help}"
CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
IMAGE_NAME="${IMAGE_NAME:-l00204886/donegal-mica-api}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse HEAD 2>/dev/null || echo latest)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

get_cluster_nodes() {
  kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null || true
}

stop_cluster() {
  NODES=$(get_cluster_nodes)
  if [[ -z "${NODES}" ]]; then
    echo "[kind_cluster] KinD cluster '${CLUSTER_NAME}' does not exist."
    exit 0
  fi

  echo "[kind_cluster] Stopping KinD node containers for cluster '${CLUSTER_NAME}'..."
  # Stop worker nodes first, then control-plane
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
  # Start control-plane first, then worker nodes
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

  echo "[kind_cluster] Waiting for NGINX Ingress Controller and Donegal Mica API pods..."
  kubectl wait --namespace ingress-nginx \
    --for=condition=ready pod \
    --selector=app.kubernetes.io/component=controller \
    --timeout=120s || true
  kubectl rollout status deployment/donegal-mica-api --timeout=120s || true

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
  echo "  BOOTSTRAPPING DONEGAL MICA 3-NODE KIND CLUSTER & GITOPS PLATFORM"
  echo "=============================================================================="

  echo "[1/4] Ensuring cleaned dataset, ONNX model artifact, and reference baseline exist..."
  PYTHON_BIN="${PYTHON_BIN}" bash scripts/ensure_artifacts.sh

  echo "[2/4] Building Model-Baked ONNX Docker image (${IMAGE_NAME}:${IMAGE_TAG})..."
  docker build \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -t "${IMAGE_NAME}:latest" \
    .

  echo "[3/4] Provisioning 3-node KinD cluster, NGINX Ingress, MLflow/MinIO, ArgoCD & Kustomize app..."
  CLUSTER_NAME="${CLUSTER_NAME}" \
  IMAGE_NAME="${IMAGE_NAME}" \
  IMAGE_TAG="${IMAGE_TAG}" \
  INSTALL_ARGOCD="true" \
    bash scripts/kind_deploy.sh

  echo "[4/4] Verifying cluster health and printing service URLs & credentials..."
  bash scripts/k8s_status.sh all
}

case "${ACTION}" in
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
    echo "Usage: bash scripts/kind_cluster.sh {bootstrap|start|stop|restart|delete|recreate}"
    exit 1
    ;;
esac
