#!/usr/bin/env bash
# ==============================================================================
# Kubernetes Multi-Node Status, HTTPS (:443) Subdomains & Credentials Inspector
# (scripts/k8s_status.sh)
# ==============================================================================

set -euo pipefail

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

MODE="${1:-all}"
GITHUB_USER="${GITHUB_USER:-L00204886}"
REPO_NAME="${REPO_NAME:-mlops-experiment-Mica}"
GITHUB_REPO="${GITHUB_REPO:-${GITHUB_USER}/${REPO_NAME}}"
TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
APP_TEST_HOST="${APP_TEST_HOST:-mica-test.localtest.me}"
APP_HOST="${APP_HOST:-mica-prod.localtest.me}"
APP_ALIAS_HOST="${APP_ALIAS_HOST:-mica.localtest.me}"
MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
ARGOCD_HOST="${ARGOCD_HOST:-argocd.localtest.me}"
RUNNER_LABELS="${RUNNER_LABELS:-kind-cluster,mlops-kind}"

print_header() {
  echo ""
  echo "=============================================================================="
  echo "  $1"
  echo "=============================================================================="
}

print_cluster_status() {
  print_header "1. MULTI-NODE KIND CLUSTER NODES (1 Control-Plane + 2 Serving Workers)"
  kubectl get nodes -o wide -L mlops.atu.ie/role,ingress-ready

  print_header "2A. TESTING NAMESPACE DEPLOYMENT & PODS (namespace: ${TESTING_NAMESPACE} — https://${APP_TEST_HOST})"
  kubectl get deployments,pods,svc,ingress -n "${TESTING_NAMESPACE}" -o wide || true

  print_header "2B. PRODUCTION NAMESPACE DEPLOYMENT & POD PLACEMENT (namespace: ${PRODUCTION_NAMESPACE} — https://${APP_HOST})"
  kubectl get deployments,pods,svc,ingress -n "${PRODUCTION_NAMESPACE}" -o wide || true

  print_header "3. NGINX INGRESS CONTROLLER & ALL HTTPS (:443) INGRESS ROUTES ACROSS NAMESPACES"
  kubectl get pods,svc -n ingress-nginx -o wide
  echo ""
  kubectl get ingress -A -o wide

  print_header "4. MLOPS INFRASTRUCTURE: STANDALONE MLFLOW (https://${MLFLOW_HOST}) & GITHUB RUNNER (namespace: mlops-infra)"
  kubectl get deployments,pods,svc,pvc,ingress -n mlops-infra -o wide || true

  if kubectl get namespace argocd >/dev/null 2>&1; then
    print_header "5. ARGOCD GITOPS CONTROL PLANE (https://${ARGOCD_HOST}) & DUAL APPLICATIONS (testing & production)"
    kubectl get pods,svc,ingress -n argocd
    echo ""
    kubectl get applications.argoproj.io -n argocd -o wide 2>/dev/null || true
  fi

  print_header "6. LIVE HTTPS (:443) CANARY HEALTH PROBES VIA NGINX INGRESS (TESTING vs PRODUCTION)"
  echo "[Testing Namespace HTTPS Canary Probe: https://${APP_TEST_HOST}/health/deep]"
  if TEST_HEALTH_JSON=$(curl -kfsS "https://${APP_TEST_HOST}/health/deep" 2>/dev/null); then
    echo "${TEST_HEALTH_JSON}"
  else
    echo "WARNING: https://${APP_TEST_HOST}/health/deep did not respond."
  fi
  echo ""
  echo "[Production Namespace HTTPS Canary Probe: https://${APP_HOST}/health/deep]"
  if PROD_HEALTH_JSON=$(curl -kfsS "https://${APP_HOST}/health/deep" 2>/dev/null); then
    echo "${PROD_HEALTH_JSON}"
  else
    echo "WARNING: https://${APP_HOST}/health/deep did not respond."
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

  print_header "SECURE HTTPS (:443) SERVICE URLS & CREDENTIALS SUMMARY"
  cat <<EOF
  [1A] Donegal Mica TESTING App (Candidate Pre-Production Validation Gate)
      - Kubernetes Namespace:        ${TESTING_NAMESPACE} (1 Replica)
      - Kustomize Overlay:           k8s/overlays/testing
      - Testing Web UI (HTTPS):      https://${APP_TEST_HOST}
      - Prediction Endpoint (POST):  https://${APP_TEST_HOST}/predict
      - Deep Canary Health Probe:    https://${APP_TEST_HOST}/health/deep
      - MLflow Registry Stage:       Validates @candidate -> promotes to @production & @champion

  [1B] Donegal Mica PRODUCTION App (Gated Live Production Serving)
      - Kubernetes Namespace:        ${PRODUCTION_NAMESPACE} (2 Anti-Affinity Replicas on worker & worker2)
      - Kustomize Overlay:           k8s/overlays/production
      - Production Web UI (HTTPS):   https://${APP_HOST}
      - Alias Web UI (HTTPS):        https://${APP_ALIAS_HOST} (or https://localhost)
      - Prediction Endpoint (POST):  https://${APP_HOST}/predict
      - Deep Canary Health Probe:    https://${APP_HOST}/health/deep
      - Prometheus Metrics:          https://${APP_HOST}/metrics

  [2] ArgoCD GitOps Dashboard & Dual Applications (HTTPS :443)
      - Web UI URL (HTTPS):          https://${ARGOCD_HOST}
      - Username:                    admin
      - Password:                    ${ARGOCD_PASSWORD}
      - Watched Git Repo:            https://github.com/${GITHUB_REPO}.git
      - Applications:                donegal-mica-testing (k8s/overlays/testing)
                                     donegal-mica-production (k8s/overlays/production)

  [3] Standalone MLflow Experiment Tracking & Model Registry (HTTPS :443)
      - MLflow Tracking UI (HTTPS):  https://${MLFLOW_HOST}
      - In-Cluster Tracking URI:     http://mlflow-tracking.mlops-infra.svc.cluster.local:5000
      - Lifecycle Aliases:           Stage 2 registers @candidate -> Stage 3B promotes @production / @champion

  [4] In-Cluster GitHub Actions Runner Pod (Hybrid Stage 2, Stage 3 & Stage 4 Execution)
      - Runner Pod Status:           ${RUNNER_POD_STATUS:-not deployed}
      - Runner Labels:               [self-hosted, ${RUNNER_LABELS}]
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
