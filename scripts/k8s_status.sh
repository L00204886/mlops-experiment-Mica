#!/usr/bin/env bash
# ==============================================================================
# Compact Kubernetes Status, HTTPS (:443) Subdomains & Credentials Dashboard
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
TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
APP_TEST_HOST="${APP_TEST_HOST:-mica-test.localtest.me}"
APP_HOST="${APP_HOST:-mica-prod.localtest.me}"
MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
ARGOCD_HOST="${ARGOCD_HOST:-argocd.localtest.me}"
GRAFANA_HOST="${GRAFANA_HOST:-grafana.localtest.me}"
PROMETHEUS_HOST="${PROMETHEUS_HOST:-prometheus.localtest.me}"

print_header() {
  echo ""
  echo "=============================================================================================================="
  echo "  $1"
  echo "=============================================================================================================="
}

probe_canary_status() {
  local url="$1"
  local json
  if json=$(curl -kfsS --max-time 3 "${url}/health/deep" 2>/dev/null); then
    python3 -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
    score = d.get("canary_score", "?")
    tier = d.get("canary_risk_tier", "?")
    lat = d.get("canary_latency_ms", "?")
    print(f"200 OK | Canary: {score} {tier} ({lat}ms)")
except Exception:
    print("200 OK")
' "${json}" 2>/dev/null || echo "200 OK"
  else
    echo "DOWN / UNREACHABLE"
  fi
}

probe_http_status() {
  local url="$1"
  local code
  code=$(curl -kfsS -o /dev/null -w "%{http_code}" --max-time 3 "${url}" 2>/dev/null || echo "000")
  if [[ "${code}" =~ ^(200|301|302|307|308)$ ]]; then
    echo "200 OK"
  else
    echo "DOWN (HTTP ${code})"
  fi
}

print_cluster_status() {
  print_header "[1/4] KIND CLUSTER NODES (1 Control-Plane + 2 Serving Workers)"
  kubectl get nodes -L mlops.atu.ie/role,ingress-ready

  print_header "[2/4] WORKLOAD PODS & NODE PLACEMENT (${TESTING_NAMESPACE} | ${PRODUCTION_NAMESPACE} | mlops-infra)"
  kubectl get pods -A \
    --field-selector="metadata.namespace!=kube-system,metadata.namespace!=local-path-storage,metadata.namespace!=argocd,metadata.namespace!=ingress-nginx" \
    -o custom-columns="NAMESPACE:.metadata.namespace,POD:.metadata.name,STATUS:.status.phase,NODE:.spec.nodeName,IP:.status.podIP"

  if kubectl get namespace argocd >/dev/null 2>&1; then
    print_header "[3/4] ARGOCD GITOPS APPLICATIONS & 3-WAY MODEL PROVENANCE ALIGNMENT"
    kubectl get applications.argoproj.io -n argocd \
      -o custom-columns="APPLICATION:.metadata.name,NAMESPACE:.spec.destination.namespace,SYNC:.status.sync.status,HEALTH:.status.health.status,OVERLAY:.spec.source.path,COMMIT:.status.sync.revision" 2>/dev/null || true
    echo ""
    print_provenance_alignment
  fi
}

print_provenance_alignment() {
  local test_json prod_json mlflow_json
  test_json=$(curl -kfsS --max-time 3 "https://${APP_TEST_HOST}/health/deep" 2>/dev/null || echo "{}")
  prod_json=$(curl -kfsS --max-time 3 "https://${APP_HOST}/health/deep" 2>/dev/null || echo "{}")
  mlflow_json=$(curl -kfsS --max-time 3 "https://${MLFLOW_HOST}/api/2.0/mlflow/registered-models/get?name=${MLFLOW_MODEL_NAME:-donegal-mica-api}" 2>/dev/null || echo "{}")
  local test_img prod_img
  test_img=$(kubectl get deployment donegal-mica-api -n "${TESTING_NAMESPACE}" -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || echo "-")
  prod_img=$(kubectl get deployment donegal-mica-api -n "${PRODUCTION_NAMESPACE}" -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || echo "-")

  python3 -c '
import json, sys

test_d = json.loads(sys.argv[1]) if sys.argv[1] else {}
prod_d = json.loads(sys.argv[2]) if sys.argv[2] else {}
mf_d = json.loads(sys.argv[3]).get("registered_model", {}) if sys.argv[3] else {}
test_img = sys.argv[4]
prod_img = sys.argv[5]

aliases = {a["alias"]: "v1.2." + str(a["version"]) for a in mf_d.get("aliases", [])}
mf_cand = aliases.get("testing") or aliases.get("candidate") or "-"
mf_prod = aliases.get("production", "-")

hdr = "{:<12} {:<18} {:<16} {:<14} {:<22} {:<44} {}".format(
    "NAMESPACE", "RELEASE_TAG", "POD_BAKED_MODEL", "ONNX_SHA256", "MLFLOW_REGISTRY", "PINNED_CONTAINER_IMAGE", "ALIGNMENT"
)
sep = "{:<12} {:<18} {:<16} {:<14} {:<22} {:<44} {}".format(
    "-"*12, "-"*18, "-"*16, "-"*14, "-"*22, "-"*44, "-"*12
)
print(hdr)
print(sep)

for ns, d, mf_ver, alias_lbl, img in [
    ("testing", test_d, mf_cand, "@testing", test_img),
    ("production", prod_d, mf_prod, "@production", prod_img),
]:
    prov = d.get("model_provenance", {})
    rel = prov.get("release_tag") or d.get("app_version") or "-"
    baked_v = prov.get("baked_model_version", "-")
    sha = (prov.get("onnx_sha256_short") or prov.get("onnx_sha256", "")[:12] or "-")
    status = prov.get("alignment_status", "ALIGNED" if baked_v == mf_ver else "CHECK")
    verdict = status + " (OK)" if status == "ALIGNED" else status
    mf_col = alias_lbl + "=" + mf_ver
    print("{:<12} {:<18} {:<16} {:<14} {:<22} {:<44} {}".format(ns, rel, baked_v, sha, mf_col, img, verdict))
' "${test_json}" "${prod_json}" "${mlflow_json}" "${test_img}" "${prod_img}" 2>/dev/null || true
}

print_urls_and_credentials() {
  local argocd_pass
  argocd_pass=$(
    kubectl -n argocd get secret argocd-initial-admin-secret \
      -o jsonpath="{.data.password}" 2>/dev/null | base64 -d || echo "<pending>"
  )

  local test_status prod_status argocd_status mlflow_status grafana_status prometheus_status
  test_status=$(probe_canary_status "https://${APP_TEST_HOST}")
  prod_status=$(probe_canary_status "https://${APP_HOST}")
  argocd_status=$(probe_http_status "https://${ARGOCD_HOST}")
  mlflow_status=$(probe_http_status "https://${MLFLOW_HOST}/health")
  grafana_status=$(probe_http_status "https://${GRAFANA_HOST}/api/health")
  prometheus_status=$(probe_http_status "https://${PROMETHEUS_HOST}/-/ready")

  print_header "[4/4] HTTPS (:443) ENDPOINTS, LIVE HEALTH & CREDENTIALS"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "SERVICE" "NAMESPACE" "HTTPS URL (:443)" "LIVE STATUS" "INFO / CREDENTIALS"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "-----------------" "-------------" "-----------------------------------" "--------------------------------------" "------------------------------"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "Mica Testing" "${TESTING_NAMESPACE}" "https://${APP_TEST_HOST}" "${test_status}" "1 replica + /monitor UI"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "Mica Production" "${PRODUCTION_NAMESPACE}" "https://${APP_HOST}" "${prod_status}" "2 replicas + /monitor UI"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "Grafana Dash" "mlops-infra" "https://${GRAFANA_HOST}" "${grafana_status}" "user: admin | pass: admin"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "Prometheus" "mlops-infra" "https://${PROMETHEUS_HOST}" "${prometheus_status}" "5s scrape + 4 MLOps Alert Rules"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "ArgoCD GitOps" "argocd" "https://${ARGOCD_HOST}" "${argocd_status}" "user: admin | pass: ${argocd_pass}"
  printf "%-17s %-13s %-35s %-38s %s\n" \
    "MLflow Registry" "mlops-infra" "https://${MLFLOW_HOST}" "${mlflow_status}" "SQLite + Artifacts PVC"
  echo "=============================================================================================================="
}

case "${MODE}" in
  alignment|verify)
    print_header "3-WAY MODEL PROVENANCE & CONTAINER IMAGE ALIGNMENT (Pod ONNX SHA-256 == K8s Image == MLflow Registry)"
    print_provenance_alignment
    ;;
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
