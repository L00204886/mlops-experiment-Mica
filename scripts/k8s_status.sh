#!/usr/bin/env bash
# ==============================================================================
# Compact Kubernetes Status, HTTPS (:443) Subdomains & Docker Hub Inspector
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
DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-l00204886}"
IMAGE_REPO="${IMAGE_REPO:-donegal-mica-api}"
DOCKERHUB_USER_LOWER="$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')"
IMAGE_NAME="${IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${IMAGE_REPO}}"
TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
APP_TEST_HOST="${APP_TEST_HOST:-mica-test.localtest.me}"
APP_HOST="${APP_HOST:-mica-prod.localtest.me}"
MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
ARGOCD_HOST="${ARGOCD_HOST:-argocd.localtest.me}"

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
  print_header "[1/5] KIND CLUSTER NODES (1 Control-Plane + 2 Serving Workers)"
  kubectl get nodes -L mlops.atu.ie/role,ingress-ready

  print_header "[2/5] WORKLOAD PODS & NODE PLACEMENT (${TESTING_NAMESPACE} | ${PRODUCTION_NAMESPACE} | mlops-infra)"
  kubectl get pods -A \
    --field-selector="metadata.namespace!=kube-system,metadata.namespace!=local-path-storage,metadata.namespace!=argocd,metadata.namespace!=ingress-nginx" \
    -o custom-columns="NAMESPACE:.metadata.namespace,POD:.metadata.name,STATUS:.status.phase,NODE:.spec.nodeName,IP:.status.podIP"

  if kubectl get namespace argocd >/dev/null 2>&1; then
    print_header "[3/5] ARGOCD GITOPS APPLICATIONS (namespace: argocd)"
    kubectl get applications.argoproj.io -n argocd \
      -o custom-columns="APPLICATION:.metadata.name,NAMESPACE:.spec.destination.namespace,SYNC:.status.sync.status,HEALTH:.status.health.status,OVERLAY:.spec.source.path,COMMIT:.status.sync.revision" 2>/dev/null || true
  fi
}

print_urls_and_credentials() {
  local argocd_pass
  argocd_pass=$(
    kubectl -n argocd get secret argocd-initial-admin-secret \
      -o jsonpath="{.data.password}" 2>/dev/null | base64 -d || echo "<pending>"
  )

  local test_status prod_status argocd_status mlflow_status
  test_status=$(probe_canary_status "https://${APP_TEST_HOST}")
  prod_status=$(probe_canary_status "https://${APP_HOST}")
  argocd_status=$(probe_http_status "https://${ARGOCD_HOST}")
  mlflow_status=$(probe_http_status "https://${MLFLOW_HOST}/health")

  print_header "[4/5] HTTPS (:443) ENDPOINTS, LIVE HEALTH & CREDENTIALS"
  printf "%-17s %-13s %-32s %-38s %s\n" \
    "SERVICE" "NAMESPACE" "HTTPS URL (:443)" "LIVE STATUS" "INFO / CREDENTIALS"
  printf "%-17s %-13s %-32s %-38s %s\n" \
    "-----------------" "-------------" "--------------------------------" "--------------------------------------" "------------------------------"
  printf "%-17s %-13s %-32s %-38s %s\n" \
    "Mica Testing" "${TESTING_NAMESPACE}" "https://${APP_TEST_HOST}" "${test_status}" "1 replica (@testing gate)"
  printf "%-17s %-13s %-32s %-38s %s\n" \
    "Mica Production" "${PRODUCTION_NAMESPACE}" "https://${APP_HOST}" "${prod_status}" "2 replicas (@production)"
  printf "%-17s %-13s %-32s %-38s %s\n" \
    "ArgoCD GitOps" "argocd" "https://${ARGOCD_HOST}" "${argocd_status}" "user: admin | pass: ${argocd_pass}"
  printf "%-17s %-13s %-32s %-38s %s\n" \
    "MLflow Registry" "mlops-infra" "https://${MLFLOW_HOST}" "${mlflow_status}" "SQLite + Artifacts PVC"
}

print_dockerhub_status() {
  print_header "[5/5] DOCKER HUB CONTAINER REGISTRY (https://hub.docker.com/r/${IMAGE_NAME}/tags)"
  python3 -c '
import json, sys, urllib.request

repo = sys.argv[1]
try:
    tok_url = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:{}:pull".format(repo)
    tok = json.loads(urllib.request.urlopen(tok_url, timeout=5).read())["token"]
    req = urllib.request.Request(
        "https://registry-1.docker.io/v2/{}/tags/list".format(repo),
        headers={"Authorization": "Bearer " + tok},
    )
    tags = json.loads(urllib.request.urlopen(req, timeout=5).read()).get("tags", [])
    ordered = sorted(tags, key=lambda x: (0 if x.startswith("v") and "-g" in x else (1 if x.startswith("v") else (2 if x == "latest" else 3)), x))[:6]
    print("{:<30} {:<46} {}".format("TAG", "OCI MANIFEST DIGEST (SHA-256)", "REGISTRY STATUS"))
    print("{} {} {}".format("-" * 30, "-" * 46, "-" * 24))
    accept = ", ".join([
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
    ])
    for t in ordered:
        mreq = urllib.request.Request(
            "https://registry-1.docker.io/v2/{}/manifests/{}".format(repo, t),
            headers={"Authorization": "Bearer " + tok, "Accept": accept},
        )
        with urllib.request.urlopen(mreq, timeout=5) as resp:
            digest = (resp.headers.get("Docker-Content-Digest") or "?")[:44]
            print("{:<30} {:<46} {}".format(t, digest, "VERIFIED ON DOCKER HUB"))
except Exception as e:
    print("Unable to query Docker Hub OCI Registry:", e)
' "${IMAGE_NAME}" || echo "Unable to query Docker Hub Registry."
  echo "=============================================================================================================="
}

case "${MODE}" in
  status)
    print_cluster_status
    ;;
  info|creds|urls)
    print_urls_and_credentials
    ;;
  dockerhub|docker)
    print_dockerhub_status
    ;;
  all|*)
    print_cluster_status
    print_urls_and_credentials
    print_dockerhub_status
    ;;
esac
