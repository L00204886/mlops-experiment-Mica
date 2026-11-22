#!/usr/bin/env bash
# ==============================================================================
# Shared Environment, Tooling & Versioning Helpers (scripts/common.sh)
# ==============================================================================
# Sourced by configure_env.sh, pipeline.sh, kind_cluster.sh, and k8s_status.sh.
# Preserves caller-provided CI environment variables (e.g. DOCKERHUB_TOKEN).

load_project_env() {
  local env_file key val
  for env_file in ".env.example" ".env"; do
    [[ -f "${env_file}" ]] || continue
    while IFS='=' read -r key val; do
      [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
      key="$(echo "${key}" | xargs)"
      if [[ "${env_file}" == ".env.example" ]]; then
        if [[ -z "${!key+x}" ]]; then
          export "${key}=${val}"
        fi
      else
        if [[ -z "${!key+x}" || -z "${!key}" ]]; then
          export "${key}=${val}"
        fi
      fi
    done < "${env_file}"
  done

  export GITHUB_USER="${GITHUB_USER:-L00204886}"
  export REPO_NAME="${REPO_NAME:-mlops-experiment-Mica}"
  export GITHUB_REPO="${GITHUB_REPO:-${GITHUB_USER}/${REPO_NAME}}"
  export GIT_BRANCH="${GIT_BRANCH:-main}"

  export DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-l00204886}"
  DOCKERHUB_USER_LOWER="$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')"
  export DOCKERHUB_USER_LOWER
  export IMAGE_REPO="${IMAGE_REPO:-donegal-mica-api}"
  export IMAGE_NAME="${IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${IMAGE_REPO}}"

  export CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
  export APP_NAME="${APP_NAME:-donegal-mica-api}"
  export TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
  export PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
  export ARGOCD_TEST_APP_NAME="${ARGOCD_TEST_APP_NAME:-donegal-mica-testing}"
  export ARGOCD_APP_NAME="${ARGOCD_APP_NAME:-donegal-mica-production}"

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
  export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-donegal-mica-risk-prediction}"
  export MLFLOW_MODEL_NAME="${MLFLOW_MODEL_NAME:-donegal-mica-api}"

  export CLEAN_CSV="${CLEAN_CSV:-data/processed/clean_mica.csv}"
  export RAW_CSV="${RAW_CSV:-data/raw/mica_houses.csv}"
  export ONNX_OUT="${ONNX_OUT:-artifacts/model.onnx}"
  export REFERENCE_OUT="${REFERENCE_OUT:-artifacts/reference_data.csv}"
  export METADATA_OUT="${METADATA_OUT:-artifacts/model_metadata.json}"
  export VALIDATION_REPORT_OUT="${VALIDATION_REPORT_OUT:-artifacts/testing_validation_report.json}"
  export REPORT_HTML="${REPORT_HTML:-artifacts/drift_report.html}"

  MAJOR_MINOR="${MAJOR_MINOR:-$(if [[ -f VERSION ]]; then cut -d. -f1-2 VERSION | tr -d '[:space:]'; else echo 1.2; fi)}"
  MODEL_VER="${MODEL_VER:-$(python3 -c 'import json; d=json.load(open("artifacts/model_metadata.json")); print(d.get("registered_model_version") or d.get("model_version") or "1")' 2>/dev/null || echo 1)}"
  SEMVER="${SEMVER:-${MAJOR_MINOR}.${MODEL_VER}}"
  SHORT_SHA="${SHORT_SHA:-$(git rev-parse --short=7 HEAD 2>/dev/null || echo local)}"
  export MAJOR_MINOR MODEL_VER SEMVER SHORT_SHA
  if [[ -z "${IMAGE_TAG:-}" ]] || [[ "${IMAGE_TAG}" =~ ^[0-9a-f]{40}$ ]]; then
    export IMAGE_TAG="v${SEMVER}-g${SHORT_SHA}"
  fi

  if [[ -f "certs/rootCA.pem" ]]; then
    export SSL_CERT_FILE="${PWD}/certs/rootCA.pem"
    export REQUESTS_CA_BUNDLE="${PWD}/certs/rootCA.pem"
    export CURL_CA_BUNDLE="${PWD}/certs/rootCA.pem"
  fi
}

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

ensure_venv_if_needed() {
  local py
  py=$(resolve_python)
  if ! "${py}" -c "import pandera, mlflow, matplotlib, skl2onnx, onnxruntime, evidently" >/dev/null 2>&1; then
    echo "[common] Bootstrapping Python 3.11 virtual environment (.venv)..."
    if command -v python3.11 >/dev/null 2>&1; then
      python3.11 -m venv .venv
      .venv/bin/pip install --upgrade pip -q
      .venv/bin/pip install -r requirements.txt -q
    else
      export PATH="${HOME}/.local/bin:${PATH}"
      if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
      fi
      uv venv --python 3.11 .venv
      uv pip install -r requirements.txt --python .venv/bin/python
    fi
  fi
}

is_k8s_cluster_reachable() {
  command -v kubectl >/dev/null 2>&1 && kubectl get nodes >/dev/null 2>&1
}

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

sync_mlflow_metadata() {
  local live_ver=""
  local mlflow_base=""
  if curl -fsS --max-time 2 "http://mlflow-tracking.mlops-infra.svc.cluster.local:5000/health" >/dev/null 2>&1; then
    mlflow_base="http://mlflow-tracking.mlops-infra.svc.cluster.local:5000"
  elif curl -kfsS --max-time 2 "https://${MLFLOW_HOST}/health" >/dev/null 2>&1; then
    mlflow_base="https://${MLFLOW_HOST}"
  fi

  if [[ -n "${mlflow_base}" ]]; then
    live_ver=$(curl -kfsS --max-time 2 "${mlflow_base}/api/2.0/mlflow/registered-models/get?name=${MLFLOW_MODEL_NAME}" 2>/dev/null | python3 -c '
import json, sys
try:
    rm = json.load(sys.stdin).get("registered_model", {})
    aliases = {a["alias"]: a["version"] for a in rm.get("aliases", [])}
    v = aliases.get("testing") or aliases.get("production") or (rm.get("latest_versions") or [{}])[0].get("version")
    if v:
        print(v)
except Exception:
    pass
' 2>/dev/null || echo "")
  fi

  if [[ -z "${live_ver}" ]] && [[ -f "${METADATA_OUT}" ]]; then
    live_ver=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("registered_model_version") or d.get("model_version") or "")' "${METADATA_OUT}" 2>/dev/null || echo "")
  fi

  if [[ -n "${live_ver}" ]]; then
    MODEL_VER="${live_ver}"
  fi
  MODEL_VER="${MODEL_VER:-1}"
  SEMVER="${MAJOR_MINOR}.${MODEL_VER}"
  if [[ -z "${IMAGE_TAG:-}" ]] || [[ "${IMAGE_TAG}" =~ ^[0-9a-f]{40}$ ]]; then
    IMAGE_TAG="v${SEMVER}-g${SHORT_SHA}"
  fi
  export MODEL_VER SEMVER IMAGE_TAG

  python3 -c '
import hashlib, json, sys
from pathlib import Path
ver = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]
semver, tag, img = sys.argv[2], sys.argv[3], sys.argv[4]
onnx_p = Path("artifacts/model.onnx")
sha = hashlib.sha256(onnx_p.read_bytes()).hexdigest() if onnx_p.exists() else ""
meta_p = Path("artifacts/model_metadata.json")
meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
meta.update({
    "registered_model_version": ver,
    "model_version": ver,
    "semver": semver,
    "release_tag": tag,
    "container_image": "{}:{}".format(img, tag),
    "onnx_sha256": sha,
})
meta_p.parent.mkdir(parents=True, exist_ok=True)
meta_p.write_text(json.dumps(meta, indent=2))
' "${MODEL_VER}" "${SEMVER}" "${IMAGE_TAG}" "${IMAGE_NAME}" 2>/dev/null || true
}
