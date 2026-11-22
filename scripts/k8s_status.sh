#!/usr/bin/env bash
# ==============================================================================
# Kubernetes Multi-Node Status, Ingress Route & Credentials Inspector
# (scripts/k8s_status.sh)
# ==============================================================================

set -euo pipefail

MODE="${1:-all}"

print_header() {
  echo ""
  echo "=============================================================================="
  echo "  $1"
  echo "=============================================================================="
}

print_cluster_status() {
  print_header "1. MULTI-NODE KIND CLUSTER NODES (1 Control-Plane + 2 Serving Workers)"
  kubectl get nodes -o wide -L mlops.atu.ie/role,ingress-ready

  print_header "2. DONEGAL MICA SERVING DEPLOYMENT, POD PLACEMENT & INGRESS (namespace: default)"
  kubectl get deployments,pods,svc,ingress -n default -o wide

  print_header "3. NGINX INGRESS CONTROLLER & ALL INGRESS ROUTES ACROSS NAMESPACES"
  kubectl get pods,svc -n ingress-nginx -o wide
  echo ""
  kubectl get ingress -A -o wide

  print_header "4. MLOPS INFRASTRUCTURE: STANDALONE MLFLOW (--serve-artifacts) & GITHUB RUNNER (namespace: mlops-infra)"
  kubectl get deployments,pods,svc,pvc,ingress -n mlops-infra -o wide || true

  if kubectl get namespace argocd >/dev/null 2>&1; then
    print_header "5. ARGOCD GITOPS CONTROL PLANE, INGRESS & APPLICATION SYNC (namespace: argocd)"
    kubectl get pods,svc,ingress -n argocd
    echo ""
    kubectl get applications.argoproj.io -n argocd -o wide 2>/dev/null || true
  fi

  print_header "6. LIVE CANARY HEALTH PROBE VIA NGINX INGRESS (GET /health/deep)"
  if HEALTH_JSON=$(curl -fsS http://localhost:8080/health/deep 2>/dev/null); then
    echo "${HEALTH_JSON}"
  else
    echo "WARNING: http://localhost:8080/health/deep did not respond."
  fi
}

print_urls_and_credentials() {
  ARGOCD_PASSWORD=$(
    kubectl -n argocd get secret argocd-initial-admin-secret \
      -o jsonpath="{.data.password}" 2>/dev/null | base64 -d || echo "<pending-secret>"
  )

  RUNNER_POD_STATUS=$(
    kubectl get pods -n mlops-infra -l app=github-actions-runner --no-headers 2>/dev/null | awk '{print $1 " (" $3 ")"}' || echo "not deployed"
  )

  print_header "SERVICE URLS & CREDENTIALS SUMMARY (ALL EXPOSED VIA NGINX INGRESS)"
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

  [3] Standalone MLflow Experiment Tracking & Artifact Registry (via NGINX Ingress)
      - MLflow Tracking UI (HTTP):   http://mlflow.localtest.me:8080
      - MLflow Tracking UI (HTTPS):  https://mlflow.localtest.me:8443
      - In-Cluster Tracking URI:     http://mlflow-tracking.mlops-infra.svc.cluster.local:5000
      - Storage Architecture:        SQLite Metadata + HTTP Artifact Proxy (--serve-artifacts on PVC)
      - Authentication:              None required

  [4] In-Cluster GitHub Actions Runner Pod (Hybrid Stage 2 & Stage 4 Execution)
      - Runner Pod Status:           ${RUNNER_POD_STATUS:-not deployed}
      - Runner Labels:               [self-hosted, kind-cluster, mlops-kind]
      - Fallback Mode:               Automatically falls back to ubuntu-latest when KinD is stopped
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
