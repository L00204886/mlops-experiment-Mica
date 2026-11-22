#!/usr/bin/env bash
# Deploy the Model-Baked ONNX Flask Container, NGINX Ingress Controller,
# Kustomize overlays, and MinIO/MLflow + ArgoCD stack (exposed via NGINX Ingress)
# into a multi-node (1 control-plane + 2 serving workers) KinD Kubernetes cluster.

set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
IMAGE_NAME="${IMAGE_NAME:-l00204886/donegal-mica-api}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
INSTALL_ARGOCD="${INSTALL_ARGOCD:-true}"
INGRESS_NGINX_MANIFEST="https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml"

# Ensure a 3-node (1 control-plane + 2 workers) KinD cluster exists
if kind get clusters | grep -qx "${CLUSTER_NAME}"; then
  NODE_COUNT=$(kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null | wc -l | tr -d ' ')
  if [[ "${NODE_COUNT}" -lt 3 ]]; then
    echo "[kind_deploy] Existing cluster '${CLUSTER_NAME}' has ${NODE_COUNT} node(s); recreating as 3-node multi-node cluster..."
    kind delete cluster --name "${CLUSTER_NAME}"
  fi
fi

if ! kind get clusters | grep -qx "${CLUSTER_NAME}"; then
  echo "[kind_deploy] Creating 3-node KinD cluster '${CLUSTER_NAME}' using kind-config.yaml..."
  kind create cluster --config kind-config.yaml
else
  echo "[kind_deploy] 3-node KinD cluster '${CLUSTER_NAME}' already exists."
fi

# Ensure worker nodes carry the serving-worker role label
for node in $(kubectl get nodes --no-headers -o custom-columns=":metadata.name" | grep "worker" || true); do
  kubectl label node "${node}" mlops.atu.ie/role=serving-worker --overwrite >/dev/null
done

echo "[kind_deploy] Installing/verifying official KinD NGINX Ingress Controller..."
kubectl apply -f "${INGRESS_NGINX_MANIFEST}"

echo "[kind_deploy] Waiting for ingress-nginx-controller to become ready on control-plane..."
kubectl wait --namespace ingress-nginx \
  --for=condition=ready pod \
  --selector=app.kubernetes.io/component=controller \
  --timeout=180s

echo "[kind_deploy] Loading Docker image ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest into all KinD nodes..."
if ! docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1; then
  if docker image inspect "${IMAGE_NAME}:latest" >/dev/null 2>&1; then
    echo "[kind_deploy] Tagging existing local ${IMAGE_NAME}:latest as ${IMAGE_NAME}:${IMAGE_TAG}..."
    docker tag "${IMAGE_NAME}:latest" "${IMAGE_NAME}:${IMAGE_TAG}"
  else
    echo "[kind_deploy] Building ${IMAGE_NAME}:${IMAGE_TAG} locally..."
    IMAGE_NAME="${IMAGE_NAME}" IMAGE_TAG="${IMAGE_TAG}" bash scripts/docker_build_push.sh
  fi
fi

KUSTOMIZE_TAG=$(grep -E 'newTag:' k8s/overlays/kind/kustomization.yaml | head -n 1 | awk '{print $2}' | tr -d '"' || true)
if [[ -n "${KUSTOMIZE_TAG}" ]] && [[ "${KUSTOMIZE_TAG}" != "${IMAGE_TAG}" ]]; then
  docker tag "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${KUSTOMIZE_TAG}"
  kind load docker-image "${IMAGE_NAME}:${KUSTOMIZE_TAG}" --name "${CLUSTER_NAME}"
fi

kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" --name "${CLUSTER_NAME}"
if [[ "${IMAGE_TAG}" != "latest" ]]; then
  kind load docker-image "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
fi

echo "[kind_deploy] Applying Kustomize infrastructure (k8s/infra) and application overlay (k8s/overlays/kind)..."
kubectl apply -k k8s/infra
kubectl apply -k k8s/overlays/kind

if [[ "${INSTALL_ARGOCD}" == "true" ]]; then
  echo "[kind_deploy] Installing/verifying ArgoCD and exposing via NGINX Ingress (argocd.localtest.me:8080)..."
  kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -n argocd --server-side --force-conflicts -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
  # Configure argocd-server to run in insecure mode behind NGINX Ingress HTTP/HTTPS proxy
  kubectl patch configmap argocd-cmd-params-cm -n argocd --type merge -p '{"data":{"server.insecure":"true"}}' >/dev/null
  kubectl rollout restart deployment/argocd-server -n argocd >/dev/null
  kubectl rollout status deployment/argocd-server -n argocd --timeout=180s
  kubectl apply -f k8s/infra/argocd-ingress.yaml
  kubectl apply -f k8s/argocd-app.yaml
fi

echo "[kind_deploy] Waiting for donegal-mica-api rollout across worker nodes..."
kubectl rollout status deployment/donegal-mica-api --timeout=120s
kubectl get pods -o wide

echo "[kind_deploy] Waiting for NGINX Ingress route to pass /health/deep canary check..."
for i in {1..15}; do
  if curl -fsS http://localhost:8080/health/deep >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
echo "[kind_deploy] Multi-node Ingress deployment ready at http://localhost:8080, http://mica.localtest.me:8080, http://argocd.localtest.me:8080, and http://mlflow.localtest.me:8080"
