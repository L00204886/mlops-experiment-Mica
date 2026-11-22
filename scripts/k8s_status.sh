#!/usr/bin/env bash
# Display live status of the 3-node KinD Kubernetes cluster, NGINX Ingress,
# Donegal Mica Flask API replicas, MLflow/MinIO infra, and ArgoCD GitOps
# (all exposed via NGINX Ingress), along with all access URLs and credentials.

set -euo pipefail

MODE="${1:-all}"

print_header() {
  echo ""
  echo "=============================================================================="
  echo "  $1"
  echo "=============================================================================="
}

ensure_argocd_ingress() {
  if ! kubectl get namespace argocd >/dev/null 2>&1 || ! kubectl get deployment argocd-server -n argocd >/dev/null 2>&1; then
    echo "[k8s_status] ArgoCD is not yet installed in the cluster. Installing ArgoCD now..."
    kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
    kubectl apply -n argocd --server-side --force-conflicts -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
  fi

  CURRENT_INSECURE=$(kubectl get configmap argocd-cmd-params-cm -n argocd -o jsonpath="{.data['server\.insecure']}" 2>/dev/null || echo "")
  if [[ "${CURRENT_INSECURE}" != "true" ]]; then
    echo "[k8s_status] Configuring argocd-server for NGINX Ingress routing (server.insecure=true)..."
    kubectl patch configmap argocd-cmd-params-cm -n argocd --type merge -p '{"data":{"server.insecure":"true"}}' >/dev/null
    kubectl rollout restart deployment/argocd-server -n argocd >/dev/null
  fi

  kubectl rollout status deployment/argocd-server -n argocd --timeout=180s >/dev/null
  kubectl apply -f k8s/infra/argocd-ingress.yaml >/dev/null
  kubectl apply -f k8s/argocd-app.yaml >/dev/null
}

print_cluster_status() {
  ensure_argocd_ingress

  print_header "1. MULTI-NODE KIND CLUSTER NODES (1 Control-Plane + 2 Serving Workers)"
  kubectl get nodes -o wide -L mlops.atu.ie/role,ingress-ready

  print_header "2. DONEGAL MICA SERVING DEPLOYMENT, POD PLACEMENT & INGRESS (namespace: default)"
  kubectl get deployments,pods,svc,ingress -n default -o wide

  print_header "3. NGINX INGRESS CONTROLLER & ALL INGRESS ROUTES Across Namespaces"
  kubectl get pods,svc -n ingress-nginx -o wide
  echo ""
  kubectl get ingress -A -o wide

  print_header "4. MLOPS INFRASTRUCTURE: MLFLOW & MINIO (namespace: mlops-infra)"
  kubectl get deployments,pods,svc,ingress -n mlops-infra -o wide || true

  print_header "5. ARGOCD GITOPS CONTROL PLANE, INGRESS & APPLICATION SYNC (namespace: argocd)"
  kubectl get pods,svc,ingress -n argocd
  echo ""
  kubectl get applications.argoproj.io -n argocd -o wide 2>/dev/null || true

  print_header "6. LIVE CANARY HEALTH PROBE VIA NGINX INGRESS (GET /health/deep)"
  if HEALTH_JSON=$(curl -fsS http://localhost:8080/health/deep 2>/dev/null); then
    echo "${HEALTH_JSON}"
  else
    echo "WARNING: http://localhost:8080/health/deep did not respond."
  fi
}

print_urls_and_credentials() {
  ensure_argocd_ingress

  ARGOCD_PASSWORD=$(
    kubectl -n argocd get secret argocd-initial-admin-secret \
      -o jsonpath="{.data.password}" 2>/dev/null | base64 -d || echo "<pending-secret>"
  )

  print_header "SERVICE URLS & CREDENTIALS SUMMARY (EXPOSED VIA NGINX INGRESS)"
  cat <<EOF
  [1] Donegal Mica Structural Risk Flask App & UI (via NGINX Ingress)
      - Dashboard UI (Localhost):    http://localhost:8080
      - Dashboard UI (Ingress Host): http://mica.localtest.me:8080
      - Prediction Endpoint (POST):  http://mica.localtest.me:8080/predict
      - Basic Liveness Probe:        http://mica.localtest.me:8080/health
      - Deep Canary Health Probe:    http://mica.localtest.me:8080/health/deep
      - Prometheus Metrics:          http://mica.localtest.me:8080/metrics
      - Authentication:              None required (Public Assessment UI & API)

  [2] ArgoCD GitOps Dashboard & API (via NGINX Ingress)
      - Web UI URL (HTTP Ingress):   http://argocd.localtest.me:8080
      - Web UI URL (HTTPS Ingress):  https://argocd.localtest.me:8443
      - Username:                    admin
      - Password:                    ${ARGOCD_PASSWORD}
      - Watched Git Repo:            https://github.com/L00204886/mlops-experiment-Mica.git
      - Watched Kustomize Path:      k8s/overlays/kind
      - Note:                        *.localtest.me automatically resolves to 127.0.0.1 (no /etc/hosts edit needed).

  [3] MLflow Experiment Tracking & MinIO Object Storage (via NGINX Ingress)
      - MLflow Tracking UI (HTTP):   http://mlflow.localtest.me:8080
      - MLflow Tracking UI (HTTPS):  https://mlflow.localtest.me:8443
      - MinIO Object Endpoint:       http://minio.localtest.me:8080
      - MinIO Credentials:           User: minioadmin | Pass: minioadmin123
EOF
  echo "=============================================================================="
}

case "${MODE}" in
  status)
    print_cluster_status
    ;;
  info|creds|urls)
    print_urls_and_credentials
    ;;
  all|*)
    print_cluster_status
    print_urls_and_credentials
    ;;
esac
