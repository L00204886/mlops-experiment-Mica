#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Compact Kubernetes Status, HTTPS (:443) Subdomains & Docker Hub Inspector
# (scripts/k8s_status.sh)
# ==============================================================================
# Purpose & Context:
#   Prints a 5-section operational dashboard for the local 3-node KinD cluster covering
#   node roles, workload pods, ArgoCD sync state, HTTPS endpoints, and Docker Hub digests.
# Inputs:  Subcommand `{all|status|info|dockerhub}` + `.env` vars.
# Outputs: Formatted terminal tables summarizing live cluster & registry state.
# Dependencies: bash, kubectl, curl, python3.
# ==============================================================================

set -euo pipefail

# Always run from the repo root so `.env` / `VERSION` / `artifacts/` resolve cleanly.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"
load_project_env

MODE="${1:-all}"

# ==============================================================================
# 1. Formatting & HTTPS/Canary Probe Helpers
# ==============================================================================
# Purpose: Print a standardized section header banner (`$1` = title).
print_header() {
  echo ""
  echo "=============================================================================================================="
  echo "  $1"
  echo "=============================================================================================================="
}

# Single table formatter shared by header, divider, and all endpoint rows.
print_endpoint_row() {
  printf "%-17s %-13s %-32s %-38s %s\n" "$1" "$2" "$3" "$4" "$5"
}

# Purpose: Probes `${1}/health/deep` (3s timeout, `-k` allows mkcert dev TLS) and formats canary summary.
# Args:    $1 - Base HTTPS URL (e.g. `https://mica-prod.localtest.me`).
# Returns (stdout): Formatted canary status string or `DOWN / UNREACHABLE`.
probe_canary_status() {
  local url="$1" json
  if json=$(curl -kfsS --max-time 3 "${url}/health/deep" 2>/dev/null); then
    python3 -c '
import json, sys
try:
    d = json.loads(sys.argv[1])
    print("200 OK | Canary: {} {} ({}ms)".format(
        d.get("canary_score", "?"),
        d.get("canary_risk_tier", "?"),
        d.get("canary_latency_ms", "?"),
    ))
except Exception:
    print("200 OK")
' "${json}" 2>/dev/null || echo "200 OK"
  else
    echo "DOWN / UNREACHABLE"
  fi
}

# Purpose: Checks HTTP(S) reachability accepting 2xx/3xx redirect status codes (3s timeout).
# Args:    $1 - Target URL.
# Returns (stdout): `"200 OK"` or `"DOWN (HTTP <code>)"`.
probe_http_status() {
  local url="$1" code
  code=$(curl -kfsS -o /dev/null -w "%{http_code}" --max-time 3 "${url}" 2>/dev/null || echo "000")
  if [[ "${code}" =~ ^(200|301|302|307|308)$ ]]; then
    echo "200 OK"
  else
    echo "DOWN (HTTP ${code})"
  fi
}

# ==============================================================================
# 2. Sections [1/5]–[3/5]: Cluster Nodes, Workload Pods & ArgoCD GitOps
# ==============================================================================
# Prints Sections [1/5]–[3/5]: KinD node roles, MLOps workload pods, and ArgoCD Application sync state.
print_cluster_status() {
  print_header "[1/5] KIND CLUSTER NODES (1 Control-Plane + 2 Serving Workers)"
  kubectl get nodes -L mlops.atu.ie/role,ingress-ready

  # Filter out Kubernetes system/ingress namespaces so only MLOps pods are listed.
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

# ==============================================================================
# 3. Section [4/5]: Live HTTPS (:443) Endpoints & Credentials
# ==============================================================================
# Prints Section [4/5]: live `*.localtest.me` HTTPS canary probes and decoded ArgoCD admin password.
print_urls_and_credentials() {
  local argocd_pass test_status prod_status argocd_status mlflow_status
  argocd_pass=$(
    kubectl -n argocd get secret argocd-initial-admin-secret \
      -o jsonpath="{.data.password}" 2>/dev/null | base64 -d || echo "<pending>"
  )

  test_status=$(probe_canary_status "https://${APP_TEST_HOST}")
  prod_status=$(probe_canary_status "https://${APP_HOST}")
  argocd_status=$(probe_http_status "https://${ARGOCD_HOST}")
  mlflow_status=$(probe_http_status "https://${MLFLOW_HOST}/health")

  print_header "[4/5] HTTPS (:443) ENDPOINTS, LIVE HEALTH & CREDENTIALS"
  print_endpoint_row "SERVICE" "NAMESPACE" "HTTPS URL (:443)" "LIVE STATUS" "INFO / CREDENTIALS"
  print_endpoint_row "-----------------" "-------------" "--------------------------------" "--------------------------------------" "------------------------------"
  print_endpoint_row "Mica Testing" "${TESTING_NAMESPACE}" "https://${APP_TEST_HOST}" "${test_status}" "1 replica (@testing gate)"
  print_endpoint_row "Mica Production" "${PRODUCTION_NAMESPACE}" "https://${APP_HOST}" "${prod_status}" "2 replicas (@production)"
  print_endpoint_row "ArgoCD GitOps" "argocd" "https://${ARGOCD_HOST}" "${argocd_status}" "user: admin | pass: ${argocd_pass}"
  print_endpoint_row "MLflow Registry" "mlops-infra" "https://${MLFLOW_HOST}" "${mlflow_status}" "SQLite + Artifacts PVC"
}

# ==============================================================================
# 4. Section [5/5]: Real-Time Docker Hub OCI Registry v2 Inspector
# ==============================================================================
# Queries Docker Hub's OCI Registry v2 API directly (anonymous pull token ->
# `/tags/list` -> `/manifests/<tag>`) instead of the paginated Hub REST API,
# ensuring newly pushed `v1.2.N-g<sha7>` tags appear immediately with digests.
print_dockerhub_status() {
  print_header "[5/5] DOCKER HUB CONTAINER REGISTRY (https://hub.docker.com/r/${IMAGE_NAME}/tags)"
  python3 -c '
import json, re, sys, urllib.request

repo = sys.argv[1]
sem_re = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-g([0-9a-f]+))?$")

try:
    tok_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    tok = json.loads(urllib.request.urlopen(tok_url, timeout=5).read())["token"]
    headers = {"Authorization": f"Bearer {tok}"}
    accept = ", ".join([
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
    ])

    def get_digest(tag_name: str) -> str:
        req = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{tag_name}",
            headers={**headers, "Accept": accept},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return (resp.headers.get("Docker-Content-Digest") or "?")[:44]

    tags_req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/tags/list", headers=headers)
    tags = json.loads(urllib.request.urlopen(tags_req, timeout=5).read()).get("tags") or []

    # Optional push timestamps from Docker Hub v2 API (unindexed brand-new OCI tags sort as newest)
    pushed_at: dict[str, str] = {}
    try:
        hub_url = f"https://hub.docker.com/v2/repositories/{repo}/tags?page_size=100&ordering=last_updated"
        hub_data = json.loads(urllib.request.urlopen(hub_url, timeout=4).read())
        for item in hub_data.get("results") or []:
            if item.get("name") and item.get("last_updated"):
                pushed_at[item["name"]] = item["last_updated"]
    except Exception:
        pass

    sha_versions = {
        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for t in tags if (m := sem_re.match(t)) and m.group(4)
    }
    candidates = [
        t for t in tags
        if (m := sem_re.match(t))
        and (m.group(4) is not None or (int(m.group(1)), int(m.group(2)), int(m.group(3))) not in sha_versions)
    ] or [t for t in tags if t not in ("latest", "production")]

    def sort_key(tag_name: str):
        m = sem_re.match(tag_name)
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)
        ts = pushed_at.get(tag_name, "9999-99-99T99:99:99Z")
        return (ver, ts, 1 if (m and m.group(4)) else 0, tag_name)

    ordered = sorted(candidates, key=sort_key, reverse=True)[:8]
    prod_digest = get_digest("production") if "production" in tags else ""
    latest_digest = get_digest("latest") if "latest" in tags else ""

    print("{:<24} {:<45} {:<18} {}".format("TAG", "OCI MANIFEST DIGEST (SHA-256)", "PUSHED (UTC)", "REGISTRY STATUS"))
    print("{} {} {} {}".format("-" * 24, "-" * 45, "-" * 18, "-" * 20))
    for t in ordered:
        digest = get_digest(t)
        raw_ts = pushed_at.get(t, "")
        ts_disp = (raw_ts[:16].replace("T", " ") + "Z") if len(raw_ts) >= 16 else "just pushed"
        if prod_digest and digest == prod_digest:
            status = "ACTIVE (:production)"
        elif latest_digest and digest == latest_digest:
            status = "VERIFIED (:latest)"
        else:
            status = "VERIFIED"
        print(f"{t:<24} {digest:<45} {ts_disp:<18} {status}")
except Exception as e:
    print("Unable to query Docker Hub OCI Registry:", e)
' "${IMAGE_NAME}" || echo "Unable to query Docker Hub Registry."
  echo "=============================================================================================================="
}

# ==============================================================================
# 5. CLI Mode Dispatcher
# ==============================================================================
case "${MODE}" in
  status)           print_cluster_status ;;
  info|creds|urls)  print_urls_and_credentials ;;
  dockerhub|docker) print_dockerhub_status ;;
  all|*)
    print_cluster_status
    print_urls_and_credentials
    print_dockerhub_status
    ;;
esac
