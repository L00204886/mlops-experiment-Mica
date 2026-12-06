#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Shared Environment, Tooling & Versioning Helpers (scripts/common.sh)
# ==============================================================================
# Purpose & Context:
#   Central shared shell library sourced by configure_env.sh, pipeline.sh,
#   kind_cluster.sh, and k8s_status.sh to keep environment loading, SemVer resolution,
#   Python runtime selection, and MLflow/GitOps synchronization uniform across scripts.
# Inputs:
#   `.env.example`, `.env`, `VERSION`, `RELAY_VERSION`, `artifacts/model_metadata.json`.
# Outputs:
#   Exported configuration/version environment variables and shared Bash utilities.
# Dependencies:
#   bash, python3, git, curl, optional kubectl and kind.
# ==============================================================================

# ==============================================================================
# 1. Environment Loading & Unified Semantic Versioning (`v1.2.<N>-g<sha7>`)
# ==============================================================================
# Auto-detects the `X.Y` major.minor SemVer prefix using a 3-tier fallback.
# Purpose: Keep container/MLflow tags anchored to repo release cadence without manual edits.
# Returns (stdout): Two-part major.minor string (e.g. "1.2", defaulting to "1.0").
# Failures: Swallows git/file errors and falls back safely to "1.0".
detect_major_minor() {
  local raw=""
  if command -v git >/dev/null 2>&1 && [[ -d .git ]]; then
    raw=$(git tag --list 'v[0-9]*.[0-9]*' --sort=-v:refname 2>/dev/null | head -n 1 || true)
  fi
  if [[ -z "${raw}" ]] && [[ -f "k8s/overlays/production/kustomization.yaml" ]]; then
    raw=$(awk '/newTag:/ {gsub(/"/, "", $2); if ($2 != "latest") print $2; exit}' "k8s/overlays/production/kustomization.yaml" 2>/dev/null || true)
  fi
  if [[ -z "${raw}" ]] && [[ -f "VERSION" ]]; then
    raw=$(tr -d '[:space:]' < VERSION)
  fi
  if [[ "${raw}" =~ ^v?([0-9]+\.[0-9]+) ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo "1.0"
  fi
}

# Purpose: Extracts the numeric registered model version from local metadata JSON
#          when an MLflow HTTP server is unreachable.
# Args:    $1 - Metadata JSON file path (default: artifacts/model_metadata.json).
# Returns (stdout): Version string if present, else empty output.
read_metadata_version() {
  local meta_file="${1:-artifacts/model_metadata.json}"
  [[ -f "${meta_file}" ]] || return 0
  python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    v = d.get("registered_model_version") or d.get("model_version") or ""
    if v:
        print(v)
except Exception:
    pass
' "${meta_file}" 2>/dev/null || true
}

# Purpose: Reads the standalone relay component SemVer from `RELAY_VERSION`.
# Returns (stdout): Bare SemVer string without leading `v` (default "1.0.0").
read_relay_version() {
  local raw="1.0.0"
  if [[ -f "RELAY_VERSION" ]]; then
    raw=$(tr -d '[:space:]' < RELAY_VERSION)
  fi
  echo "${raw#v}"
}

# Purpose: Loads `.env.example` then `.env` without clobbering non-empty CI secrets,
#          normalizes image names, and exports unified `SEMVER` and `IMAGE_TAG`.
# Env:     Reads/preserves caller CI env vars (`DOCKERHUB_TOKEN`, `EXPLICIT_IMAGE_TAG`, etc.).
# Side Effects: Exports all project config, path, and SemVer variables into caller shell.
load_project_env() {
  local env_file key val
  # Load `.env.example` then `.env`, never overwriting non-empty CI secrets (like DOCKERHUB_TOKEN).
  for env_file in ".env.example" ".env"; do
    [[ -f "${env_file}" ]] || continue
    while IFS='=' read -r key val; do
      [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
      key="$(echo "${key}" | xargs)"
      if [[ "${env_file}" == ".env.example" ]]; then
        [[ -z "${!key+x}" ]] && export "${key}=${val}"
      else
        [[ -z "${!key+x}" || -z "${!key}" ]] && export "${key}=${val}"
      fi
    done < "${env_file}"
  done

  export GITHUB_USER="${GITHUB_USER:-L00204886}"
  export REPO_NAME="${REPO_NAME:-mlops-experiment-Mica}"
  export GITHUB_REPO="${GITHUB_REPO:-${GITHUB_USER}/${REPO_NAME}}"
  export GIT_BRANCH="${GIT_BRANCH:-main}"
  export GITOPS_BRANCH="${GITOPS_BRANCH:-gitops}"

  export DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-l00204886}"
  DOCKERHUB_USER_LOWER="$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')"
  export DOCKERHUB_USER_LOWER
  export IMAGE_REPO="${IMAGE_REPO:-donegal-mica-api}"
  export IMAGE_NAME="${IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${IMAGE_REPO}}"
  export RELAY_IMAGE_REPO="${RELAY_IMAGE_REPO:-donegal-mica-relay}"
  export RELAY_IMAGE_NAME="${RELAY_IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${RELAY_IMAGE_REPO}}"
  export RELAY_VERSION="$(read_relay_version)"

  export CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
  export APP_NAME="${APP_NAME:-donegal-mica-api}"
  export TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
  export PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
  export ARGOCD_TEST_APP_NAME="${ARGOCD_TEST_APP_NAME:-donegal-mica-testing}"
  export ARGOCD_APP_NAME="${ARGOCD_APP_NAME:-donegal-mica-production}"
  export ARGOCD_RELAY_APP_NAME="${ARGOCD_RELAY_APP_NAME:-donegal-mica-relay}"

  export INGRESS_HTTP_PORT="${INGRESS_HTTP_PORT:-80}"
  export INGRESS_HTTPS_PORT="${INGRESS_HTTPS_PORT:-443}"
  export LOCAL_SERVE_PORT="${LOCAL_SERVE_PORT:-5050}"

  export APP_TEST_HOST="${APP_TEST_HOST:-mica-test.localtest.me}"
  export APP_HOST="${APP_HOST:-mica-prod.localtest.me}"
  export MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
  export ARGOCD_HOST="${ARGOCD_HOST:-argocd.localtest.me}"
  export GRAFANA_HOST="${GRAFANA_HOST:-grafana.localtest.me}"
  export PROMETHEUS_HOST="${PROMETHEUS_HOST:-prometheus.localtest.me}"
  export TLS_SECRET_NAME="${TLS_SECRET_NAME:-localtest-tls}"

  export INSTALL_ARGOCD="${INSTALL_ARGOCD:-true}"
  export INSTALL_RUNNER="${INSTALL_RUNNER:-true}"
  export RUNNER_NAME="${RUNNER_NAME:-kind-mlops-worker-runner}"
  export RUNNER_LABELS="${RUNNER_LABELS:-kind-cluster,mlops-kind}"

  export DATA_ROWS="${DATA_ROWS:-500}"
  export RANDOM_SEED="${RANDOM_SEED:-42}"
  export MIN_R2="${MIN_R2:-0.80}"
  export DRIFT_THRESHOLD="${DRIFT_THRESHOLD:-0.30}"
  export DRIFT_WINDOW_SIZE="${DRIFT_WINDOW_SIZE:-300}"
  export DRIFT_MIN_SAMPLES="${DRIFT_MIN_SAMPLES:-100}"
  export DRIFT_LOOKBACK_DAYS="${DRIFT_LOOKBACK_DAYS:-30}"
  export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-donegal-mica-risk-prediction}"
  export MLFLOW_MODEL_NAME="${MLFLOW_MODEL_NAME:-donegal-mica-api}"

  export INFRA_NAMESPACE="${INFRA_NAMESPACE:-mlops-infra}"
  export PROMETHEUS_SCRAPE_INTERVAL="${PROMETHEUS_SCRAPE_INTERVAL:-2s}"
  export GRAFANA_REFRESH_INTERVAL="${GRAFANA_REFRESH_INTERVAL:-2s}"
  export GRAFANA_ADMIN_USER="${GRAFANA_ADMIN_USER:-admin}"
  export GRAFANA_ADMIN_PASSWORD="${GRAFANA_ADMIN_PASSWORD:-admin}"
  export ALERT_EVAL_INTERVAL="${ALERT_EVAL_INTERVAL:-10s}"
  export ALERT_FOR_DURATION="${ALERT_FOR_DURATION:-10s}"
  export ALERT_REPEAT_INTERVAL="${ALERT_REPEAT_INTERVAL:-15m}"
  export RELAY_COOLDOWN_SECONDS="${RELAY_COOLDOWN_SECONDS:-300}"
  export GITHUB_STATUS_CACHE_SECONDS="${GITHUB_STATUS_CACHE_SECONDS:-5}"
  export LATENCY_SLO_SECONDS="${LATENCY_SLO_SECONDS:-0.005}"

  export CLEAN_CSV="${CLEAN_CSV:-data/processed/clean_mica.csv}"
  export RAW_CSV="${RAW_CSV:-data/raw/mica_houses.csv}"
  export ONNX_OUT="${ONNX_OUT:-artifacts/model.onnx}"
  export REFERENCE_OUT="${REFERENCE_OUT:-artifacts/reference_data.csv}"
  export METADATA_OUT="${METADATA_OUT:-artifacts/model_metadata.json}"
  export VALIDATION_REPORT_OUT="${VALIDATION_REPORT_OUT:-artifacts/testing_validation_report.json}"
  export REPORT_HTML="${REPORT_HTML:-artifacts/drift_report.html}"

  # Preserve caller-supplied `IMAGE_TAG` (for manual GitOps pin/rollback), ignoring raw 40-char Git SHAs
  # and auto-generated tags inherited from a parent script's `load_project_env`.
  EXPLICIT_IMAGE_TAG="${EXPLICIT_IMAGE_TAG:-}"
  if [[ -z "${EXPLICIT_IMAGE_TAG}" ]] && [[ "${_AUTO_IMAGE_TAG:-}" != "true" ]] && [[ -n "${IMAGE_TAG:-}" ]] && [[ ! "${IMAGE_TAG}" =~ ^[0-9a-f]{40}$ ]]; then
    EXPLICIT_IMAGE_TAG="${IMAGE_TAG}"
  fi

  # Auto-detect unified SemVer (`<X.Y>.<MLFLOW_VER>`) and `v<X.Y>.<N>-g<sha7>` image tag.
  MAJOR_MINOR="${MAJOR_MINOR:-$(detect_major_minor)}"
  MODEL_VER="${MODEL_VER:-$(read_metadata_version "${METADATA_OUT}")}"
  MODEL_VER="${MODEL_VER:-1}"
  SEMVER="${SEMVER:-${MAJOR_MINOR}.${MODEL_VER}}"
  SHORT_SHA="${SHORT_SHA:-$(git rev-parse --short=7 HEAD 2>/dev/null || echo local)}"
  if [[ -n "${EXPLICIT_IMAGE_TAG}" ]]; then
    IMAGE_TAG="${EXPLICIT_IMAGE_TAG}"
    _AUTO_IMAGE_TAG="false"
    if [[ "${EXPLICIT_IMAGE_TAG}" =~ ^v([0-9]+\.[0-9]+\.([0-9]+)) ]]; then
      SEMVER="${BASH_REMATCH[1]}"
      MODEL_VER="${BASH_REMATCH[2]}"
    fi
  elif [[ -z "${IMAGE_TAG:-}" ]] || [[ "${_AUTO_IMAGE_TAG:-}" == "true" ]] || [[ "${IMAGE_TAG}" =~ ^[0-9a-f]{40}$ ]]; then
    IMAGE_TAG="v${SEMVER}-g${SHORT_SHA}"
    _AUTO_IMAGE_TAG="true"
  fi
  export EXPLICIT_IMAGE_TAG _AUTO_IMAGE_TAG MAJOR_MINOR MODEL_VER SEMVER SHORT_SHA IMAGE_TAG
}

# ==============================================================================
# 2. Python Runtime & Kubernetes Reachability Helpers
# ==============================================================================
# Purpose: Selects the Python interpreter in priority order so local `.venv`, CI cache,
#          and system Python 3.11 run identically.
# Env:     Optional `PYTHON_BIN` override.
# Returns (stdout): Path or binary name of the chosen Python executable.
resolve_python() {
  if [[ -x ".venv/bin/python" ]]; then
    echo ".venv/bin/python"
  elif [[ -n "${PYTHON_BIN:-}" ]] && [[ -x "${PYTHON_BIN}" ]]; then
    echo "${PYTHON_BIN}"
  elif command -v python3.11 >/dev/null 2>&1; then
    echo "python3.11"
  elif command -v python3 >/dev/null 2>&1; then
    echo "python3"
  else
    echo "python"
  fi
}

# Purpose: Bootstraps an isolated Python 3.11 virtualenv (`requirements/pipeline.txt`)
#          when running on a runner or fresh checkout missing ML dependencies.
# Side Effects: Creates `.venv` (or `/tmp/mica-runner-venv` symlinked to `.venv` on KinD runner).
# Fallbacks: Uses `python3.11 -m venv` + `pip`, or installs `uv` when `python3.11` is absent.
ensure_venv_if_needed() {
  local venv_target=".venv"
  if [[ -d "/tmp/runner" ]]; then
    venv_target="/tmp/mica-runner-venv"
    if [[ -x "${venv_target}/bin/python" ]]; then
      ln -sfn "${venv_target}" .venv
    fi
  fi
  local py
  py=$(resolve_python)
  if ! "${py}" -c "import pandera, mlflow, matplotlib, skl2onnx, onnxruntime, evidently" >/dev/null 2>&1; then
    echo "[common] Bootstrapping Python 3.11 virtual environment (${venv_target})..."
    if command -v python3.11 >/dev/null 2>&1; then
      python3.11 -m venv "${venv_target}"
      "${venv_target}/bin/pip" install --upgrade pip -q
      "${venv_target}/bin/pip" install -r requirements/pipeline.txt -q
    else
      export PATH="${HOME}/.local/bin:${PATH}"
      command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
      uv venv --python 3.11 "${venv_target}"
      uv pip install -r requirements/pipeline.txt --python "${venv_target}/bin/python"
    fi
    if [[ "${venv_target}" != ".venv" ]]; then
      ln -sfn "${venv_target}" .venv
    fi
  fi
}

# Purpose: Non-failing Kubernetes API reachability check.
# Returns: Exit 0 when `kubectl get nodes` succeeds; non-zero otherwise (cloud CI / unprivileged runner).
is_k8s_cluster_reachable() {
  command -v kubectl >/dev/null 2>&1 && kubectl get nodes >/dev/null 2>&1
}

# Purpose: Checks whether local KinD cluster `${1:-CLUSTER_NAME}` exists.
# Args:    $1 - Optional cluster name (default: `${CLUSTER_NAME}`).
# Notes:   Captures `kind get clusters` into a variable before substring matching so
#          `set -o pipefail` cannot false-fail on `SIGPIPE` (`exit 141`) from early pipe exit.
kind_cluster_exists() {
  local name="${1:-${CLUSTER_NAME}}" clusters=""
  command -v kind >/dev/null 2>&1 || return 1
  clusters=$(kind get clusters 2>/dev/null || true)
  [[ $'\n'"${clusters}"$'\n' == *$'\n'"${name}"$'\n'* ]]
}

# ==============================================================================
# 3. MLflow URI Auto-Detection & Metadata Synchronization
# ==============================================================================
# Purpose: Resolves the active MLflow Tracking URI using a 4-tier environment priority:
#          explicit override -> in-cluster HTTP DNS -> local mkcert HTTPS Ingress -> `./mlruns`.
# Timeouts: 2s curl probe per HTTP/HTTPS tier to fail fast in offline CI.
# Returns (stdout): Resolved MLflow tracking URI or filesystem directory.
resolve_mlflow_uri() {
  if [[ -n "${MLFLOW_TRACKING_URI:-}" ]]; then
    echo "${MLFLOW_TRACKING_URI}"
  elif curl -fsS --max-time 2 "http://mlflow-tracking.mlops-infra.svc.cluster.local:5000/health" >/dev/null 2>&1; then
    echo "http://mlflow-tracking.mlops-infra.svc.cluster.local:5000"
  elif curl -kfsS --max-time 2 "https://${MLFLOW_HOST}/health" >/dev/null 2>&1; then
    echo "https://${MLFLOW_HOST}"
  else
    echo "./mlruns"
  fi
}

# Purpose: Sets `MLFLOW_URI` and optional `MLFLOW_CA` for Python HTTPS trust.
# Side Effects: Sets shell variables `MLFLOW_URI` and `MLFLOW_CA`.
resolve_mlflow_tls_env() {
  MLFLOW_URI=$(resolve_mlflow_uri)
  MLFLOW_CA=""
  if [[ "${MLFLOW_URI}" == https://* ]] && [[ -f "certs/rootCA.pem" ]] && [[ "${MLFLOW_TRACKING_INSECURE_TLS:-false}" != "true" ]]; then
    MLFLOW_CA="${PWD}/certs/rootCA.pem"
  fi
}

# Purpose: Extracts `SEMVER` (`X.Y.Z`) and numeric `MODEL_VER` (`Z`) from a release tag.
# Args:    $1 - Docker/Git release tag (e.g. `v1.2.43-g9f5e631`).
# Side Effects: Exports `SEMVER` and `MODEL_VER`.
derive_semver_from_tag() {
  local tag="$1"
  if [[ "${tag}" =~ ^v([0-9]+\.[0-9]+\.([0-9]+)) ]]; then
    SEMVER="${BASH_REMATCH[1]}"
    MODEL_VER="${BASH_REMATCH[2]}"
    export SEMVER MODEL_VER
  fi
}

# Purpose: Finds the highest published `vX.Y.<N>` patch integer across `origin/${GITOPS_BRANCH}`
#          and Docker Hub tags so fresh registries never regress to lower version numbers.
# Returns (stdout): Highest integer `N` (or `"0"` if offline / none found; 4s registry timeout).
resolve_published_version_floor() {
  git fetch origin "+refs/heads/${GITOPS_BRANCH}:refs/remotes/origin/${GITOPS_BRANCH}" >/dev/null 2>&1 || true
  python3 - "${IMAGE_NAME}" "${MAJOR_MINOR}" "${GITOPS_BRANCH}" <<'PY' 2>/dev/null || echo "0"
import json, re, subprocess, sys, urllib.request

repo, mm, gitops_branch = sys.argv[1], sys.argv[2], sys.argv[3]
pat = re.compile(rf"v?{re.escape(mm)}\.(\d+)")
max_v = 0

for env in ("production", "testing"):
    try:
        out = subprocess.check_output(
            ["git", "show", f"origin/{gitops_branch}:k8s/overlays/{env}/kustomization.yaml"],
            stderr=subprocess.DEVNULL, text=True,
        )
        for m in pat.finditer(out):
            max_v = max(max_v, int(m.group(1)))
    except Exception:
        pass

try:
    tok_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    tok = json.loads(urllib.request.urlopen(tok_url, timeout=4).read())["token"]
    req = urllib.request.Request(
        f"https://registry-1.docker.io/v2/{repo}/tags/list",
        headers={"Authorization": f"Bearer {tok}"},
    )
    for t in json.loads(urllib.request.urlopen(req, timeout=4).read()).get("tags") or []:
        m = pat.match(t)
        if m:
            max_v = max(max_v, int(m.group(1)))
except Exception:
    pass

print(max_v)
PY
}

# Purpose: Resolves active model version (`model_metadata.json` -> live MLflow aliases),
#          exports aligned `MODEL_VER`/`SEMVER`/`IMAGE_TAG`, and stamps SHA-256 + release tags
#          into `artifacts/model_metadata.json` prior to container build/promotion.
# Side Effects: Exports `MODEL_VER`, `SEMVER`, `IMAGE_TAG` and updates `${METADATA_OUT}`.
sync_mlflow_metadata() {
  local live_ver="" meta_ver="" mlflow_base
  mlflow_base=$(resolve_mlflow_uri)
  meta_ver=$(read_metadata_version "${METADATA_OUT}")

  if [[ -n "${meta_ver}" ]]; then
    MODEL_VER="${meta_ver}"
  else
    if [[ "${mlflow_base}" == http* ]]; then
      live_ver=$(curl -kfsS --max-time 2 "${mlflow_base}/api/2.0/mlflow/registered-models/get?name=${MLFLOW_MODEL_NAME}" 2>/dev/null | python3 -c '
import json, sys
try:
    rm = json.load(sys.stdin).get("registered_model", {})
    aliases = {a["alias"]: a["version"] for a in rm.get("aliases", [])}
    v = aliases.get("candidate") or aliases.get("testing") or aliases.get("production") or (rm.get("latest_versions") or [{}])[0].get("version")
    if v:
        print(v)
except Exception:
    pass
' 2>/dev/null || echo "")
    fi
    [[ -n "${live_ver}" ]] && MODEL_VER="${live_ver}"
  fi
  MODEL_VER="${MODEL_VER:-1}"
  SEMVER="${MAJOR_MINOR}.${MODEL_VER}"
  if [[ -n "${EXPLICIT_IMAGE_TAG:-}" ]]; then
    IMAGE_TAG="${EXPLICIT_IMAGE_TAG}"
    derive_semver_from_tag "${EXPLICIT_IMAGE_TAG}"
  else
    IMAGE_TAG="v${SEMVER}-g${SHORT_SHA}"
  fi
  export MODEL_VER SEMVER IMAGE_TAG

  # Stamp deterministic `onnx_sha256`, `semver`, and `release_tag` into `model_metadata.json` before image build.
  python3 -c '
import hashlib, json, sys
from pathlib import Path
ver = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]
semver, tag, img, meta_file = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
onnx_p = Path("artifacts/model.onnx")
sha = hashlib.sha256(onnx_p.read_bytes()).hexdigest() if onnx_p.exists() else ""
meta_p = Path(meta_file)
meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
meta.update({
    "registered_model_version": ver,
    "model_version": ver,
    "semver": semver,
    "release_tag": tag,
    "container_image": f"{img}:{tag}",
    "onnx_sha256": sha,
})
meta_p.parent.mkdir(parents=True, exist_ok=True)
meta_p.write_text(json.dumps(meta, indent=2))
' "${MODEL_VER}" "${SEMVER}" "${IMAGE_TAG}" "${IMAGE_NAME}" "${METADATA_OUT}" 2>/dev/null || true
}
