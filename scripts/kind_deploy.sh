#!/usr/bin/env bash
# Deploy the Model-Baked ONNX Flask Container, Kustomize overlays, and optional
# MinIO/MLflow + ArgoCD stack into a local KinD Kubernetes cluster.

set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
IMAGE_NAME="${IMAGE_NAME:-eamonfoy/donegal-mica-api}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
INSTALL_ARGOCD="${INSTALL_ARGOCD:-false}"

if ! kind get clusters | grep -qx "${CLUSTER_NAME}"; then
  echo "[kind_deploy] Creating KinD cluster '${CLUSTER_NAME}' using kind-config.yaml..."
  kind create cluster --config kind-config.yaml
else
  echo "[kind_deploy] KinD cluster '${CLUSTER_NAME}' already exists."
fi

echo "[kind_deploy] Loading Docker image ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest into KinD..."
kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" --name "${CLUSTER_NAME}"
if [[ "${IMAGE_TAG}" != "latest" ]]; then
  kind load docker-image "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
fi

echo "[kind_deploy] Applying Kustomize infrastructure (k8s/infra) and application overlay (k8s/overlays/kind)..."
kubectl apply -k k8s/infra
kubectl apply -k k8s/overlays/kind

if [[ "${INSTALL_ARGOCD}" == "true" ]]; then
  echo "[kind_deploy] Installing ArgoCD and registering k8s/argocd-app.yaml..."
  kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
  kubectl apply -f k8s/argocd-app.yaml
fi

echo "[kind_deploy] Waiting for donegal-mica-api rollout..."
kubectl rollout status deployment/donegal-mica-api --timeout=120s
echo "[kind_deploy] Deployment ready at http://localhost:8080 (NodePort 30080)"
