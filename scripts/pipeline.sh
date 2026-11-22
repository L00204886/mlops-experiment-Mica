#!/usr/bin/env bash
# ==============================================================================
# Consolidated MLOps Pipeline Executor (scripts/pipeline.sh)
# ==============================================================================
# Subcommands:
#   - train              : Stage 2 training, MLflow @candidate registration, R2 >= 0.80 gate & ONNX export
#   - ensure-artifacts   : Ensure model.onnx and reference_data.csv exist before container build or drift check
#   - docker-build-push  : Stage 3A multi-stage Docker build and optional Docker Hub push
#   - deploy-testing     : Stage 3B update k8s/overlays/testing image tag & deploy to testing namespace
#   - validate-testing   : Stage 3C run 4-gate validation on testing namespace & promote MLflow -> @production
#   - promote-production : Stage 3D update k8s/overlays/production image tag & commit [skip ci] to main
#   - gitops-promote     : Full gated promotion (deploy-testing -> validate-testing -> promote-production)
#   - drift-retrain      : Stage 4 Evidently drift monitor and automated Stage 2 dispatch

set -euo pipefail

# Load defaults from .env.example and local overrides from .env (preserving caller env vars)
if [[ -f ".env.example" ]]; then
  while IFS='=' read -r key val; do
    [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
    key="$(echo "${key}" | xargs)"
    if [[ -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < ".env.example"
fi
if [[ -f ".env" ]]; then
  while IFS='=' read -r key val; do
    [[ -z "${key}" || "${key}" =~ ^[[:space:]]*# ]] && continue
    key="$(echo "${key}" | xargs)"
    if [[ -z "${!key+x}" || -z "${!key}" ]]; then
      export "${key}=${val}"
    fi
  done < ".env"
fi

ACTION="${1:-help}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CLEAN_CSV="${CLEAN_CSV:-data/processed/clean_mica.csv}"
RAW_CSV="${RAW_CSV:-data/raw/mica_houses.csv}"
ONNX_OUT="${ONNX_OUT:-artifacts/model.onnx}"
REFERENCE_OUT="${REFERENCE_OUT:-artifacts/reference_data.csv}"
METADATA_OUT="${METADATA_OUT:-artifacts/model_metadata.json}"
VALIDATION_REPORT_OUT="${VALIDATION_REPORT_OUT:-artifacts/testing_validation_report.json}"
REPORT_HTML="${REPORT_HTML:-artifacts/drift_report.html}"

DATA_ROWS="${DATA_ROWS:-500}"
RANDOM_SEED="${RANDOM_SEED:-42}"
MIN_R2="${MIN_R2:-0.80}"
DRIFT_THRESHOLD="${DRIFT_THRESHOLD:-0.30}"

GITHUB_USER="${GITHUB_USER:-L00204886}"
REPO_NAME="${REPO_NAME:-mlops-experiment-Mica}"
GITHUB_REPO="${GITHUB_REPO:-${GITHUB_USER}/${REPO_NAME}}"
GIT_BRANCH="${GIT_BRANCH:-main}"

DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-l00204886}"
IMAGE_REPO="${IMAGE_REPO:-donegal-mica-api}"
DOCKERHUB_USER_LOWER="$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')"
IMAGE_NAME="${IMAGE_NAME:-${DOCKERHUB_USER_LOWER}/${IMAGE_REPO}}"
MAJOR_MINOR="${MAJOR_MINOR:-$(if [[ -f VERSION ]]; then cut -d. -f1-2 VERSION | tr -d '[:space:]'; else echo 1.2; fi)}"
MODEL_VER="${MODEL_VER:-$(python3 -c 'import json; d=json.load(open("artifacts/model_metadata.json")); print(d.get("registered_model_version") or d.get("model_version") or "3")' 2>/dev/null || echo 3)}"
SEMVER="${SEMVER:-${MAJOR_MINOR}.${MODEL_VER}}"
SHORT_SHA="${SHORT_SHA:-$(git rev-parse --short=7 HEAD 2>/dev/null || echo local)}"
IMAGE_TAG="${IMAGE_TAG:-v${SEMVER}-g${SHORT_SHA}}"

CLUSTER_NAME="${CLUSTER_NAME:-donegal-mica-mlops}"
TESTING_NAMESPACE="${TESTING_NAMESPACE:-testing}"
PRODUCTION_NAMESPACE="${PRODUCTION_NAMESPACE:-production}"
APP_TEST_HOST="${APP_TEST_HOST:-mica-test.localtest.me}"
APP_HOST="${APP_HOST:-mica-prod.localtest.me}"
MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
INGRESS_HTTP_PORT="${INGRESS_HTTP_PORT:-80}"
INGRESS_HTTPS_PORT="${INGRESS_HTTPS_PORT:-443}"

if [[ -f "certs/rootCA.pem" ]]; then
  export SSL_CERT_FILE="${PWD}/certs/rootCA.pem"
  export REQUESTS_CA_BUNDLE="${PWD}/certs/rootCA.pem"
  export CURL_CA_BUNDLE="${PWD}/certs/rootCA.pem"
fi

resolve_python() {
  if [[ -x ".venv/bin/python" ]]; then
    echo ".venv/bin/python"
  elif [[ -x "${PYTHON_BIN}" ]]; then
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
    echo "[pipeline] Bootstrapping Python 3.11 virtual environment (.venv)..."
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

resolve_mlflow_uri() {
  if [[ -n "${MLFLOW_TRACKING_URI:-}" ]]; then
    echo "${MLFLOW_TRACKING_URI}"
  elif curl -fsS --max-time 2 http://mlflow-tracking.mlops-infra.svc.cluster.local:5000/health >/dev/null 2>&1; then
    echo "http://mlflow-tracking.mlops-infra.svc.cluster.local:5000"
  elif curl -kfsS --max-time 2 "https://${MLFLOW_HOST}/health" >/dev/null 2>&1; then
    echo "https://${MLFLOW_HOST}"
  elif curl -fsS --max-time 2 "http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT}/health" >/dev/null 2>&1; then
    echo "http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT}"
  else
    echo "./mlruns"
  fi
}

is_k8s_cluster_reachable() {
  command -v kubectl >/dev/null 2>&1 && kubectl get nodes >/dev/null 2>&1
}

run_train() {
  ensure_venv_if_needed
  local py
  py=$(resolve_python)

  if [[ ! -f "${CLEAN_CSV}" ]]; then
    echo "[pipeline:train] Cleaned dataset not found at ${CLEAN_CSV}. Generating and cleaning raw dataset..."
    "${py}" src/generate_data.py --output "${RAW_CSV}" --rows "${DATA_ROWS}" --seed "${RANDOM_SEED}"
    "${py}" src/clean_preprocess.py --input "${RAW_CSV}" --output "${CLEAN_CSV}"
  fi

  local tracking_uri
  tracking_uri=$(resolve_mlflow_uri)
  echo "[pipeline:train] Running Stage 2 training (MLFLOW_TRACKING_URI=${tracking_uri}, R2 gate >= ${MIN_R2})..."
  echo "[pipeline:train] Registering model in MLflow as @candidate / @staging (awaiting testing namespace validation)..."
  MLFLOW_TRACKING_URI="${tracking_uri}" "${py}" src/train.py \
    --input "${CLEAN_CSV}" \
    --onnx-out "${ONNX_OUT}" \
    --reference-out "${REFERENCE_OUT}" \
    --min-r2 "${MIN_R2}"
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
    live_ver=$(curl -kfsS --max-time 2 "${mlflow_base}/api/2.0/mlflow/registered-models/get?name=${MLFLOW_MODEL_NAME:-donegal-mica-api}" 2>/dev/null | python3 -c '
import json, sys
try:
    rm = json.load(sys.stdin).get("registered_model", {})
    aliases = {a["alias"]: a["version"] for a in rm.get("aliases", [])}
    v = aliases.get("testing") or aliases.get("candidate") or aliases.get("production") or (rm.get("latest_versions") or [{}])[0].get("version")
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

  python3 -c '
import hashlib, json, sys
from pathlib import Path
ver, semver, tag, img = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
onnx_p = Path("artifacts/model.onnx")
sha = hashlib.sha256(onnx_p.read_bytes()).hexdigest() if onnx_p.exists() else ""
meta_p = Path("artifacts/model_metadata.json")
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
' "${MODEL_VER}" "${SEMVER}" "${IMAGE_TAG}" "${IMAGE_NAME}" 2>/dev/null || true
}

run_ensure_artifacts() {
  if [[ ! -f "${ONNX_OUT}" ]] || [[ ! -f "${REFERENCE_OUT}" ]]; then
    echo "[pipeline:ensure-artifacts] Missing ${ONNX_OUT} or ${REFERENCE_OUT}. Running training pipeline..."
    run_train
  else
    echo "[pipeline:ensure-artifacts] Found existing ${ONNX_OUT} and ${REFERENCE_OUT}."
  fi
  sync_mlflow_metadata
}

run_docker_build_push() {
  run_ensure_artifacts
  local semver_tag="v${SEMVER}"

  echo "[pipeline:docker] Building ${IMAGE_NAME}:${IMAGE_TAG}, ${IMAGE_NAME}:${semver_tag}, and ${IMAGE_NAME}:latest..."
  docker build \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -t "${IMAGE_NAME}:${semver_tag}" \
    -t "${IMAGE_NAME}:latest" \
    .

  if command -v kind >/dev/null 2>&1 && kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    echo "[pipeline:docker] Loading ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:${semver_tag} into KinD cluster '${CLUSTER_NAME}'..."
    kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${semver_tag}" "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
  fi

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    local user_lower
    user_lower=$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')
    echo "[pipeline:docker] Logging in to Docker Hub as ${user_lower}..."
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${user_lower}" --password-stdin
    echo "[pipeline:docker] Pushing ${IMAGE_NAME}:${IMAGE_TAG}, ${IMAGE_NAME}:${semver_tag}, and ${IMAGE_NAME}:latest to Docker Hub..."
    docker push "${IMAGE_NAME}:${IMAGE_TAG}"
    docker push "${IMAGE_NAME}:${semver_tag}"
    docker push "${IMAGE_NAME}:latest"
  else
    echo "[pipeline:docker] DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set; skipping remote Docker Hub push."
  fi
}

run_deploy_testing() {
  sync_mlflow_metadata
  echo "[pipeline:deploy-testing] Updating Kustomize testing overlay (k8s/overlays/testing/kustomization.yaml) -> ${IMAGE_NAME}:${IMAGE_TAG}..."
  if [[ -f "k8s/overlays/testing/kustomization.yaml" ]]; then
    sed -i.bak -E "s|newName: .*|newName: ${IMAGE_NAME}|g" k8s/overlays/testing/kustomization.yaml
    sed -i.bak -E "s|newTag: .*|newTag: \"${IMAGE_TAG}\"|g" k8s/overlays/testing/kustomization.yaml
    sed -i.bak -E "s|app\.kubernetes\.io/version: .*|app.kubernetes.io/version: \"${IMAGE_TAG}\"|g" k8s/overlays/testing/kustomization.yaml
    sed -i.bak -E "s|mlops\.atu\.ie/semver: .*|mlops.atu.ie/semver: \"v${SEMVER}\"|g" k8s/overlays/testing/kustomization.yaml
    sed -i.bak -E "s|mlops\.atu\.ie/model-version: .*|mlops.atu.ie/model-version: \"v${SEMVER}\"|g" k8s/overlays/testing/kustomization.yaml
    rm -f k8s/overlays/testing/kustomization.yaml.bak
  fi

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/testing >/dev/null
    echo "[pipeline:deploy-testing] Verified Kustomize overlay k8s/overlays/testing renders cleanly."
  fi

  if is_k8s_cluster_reachable; then
    echo "[pipeline:deploy-testing] Kubernetes cluster detected! Deploying candidate build to namespace '${TESTING_NAMESPACE}'..."
    kubectl create namespace "${TESTING_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    kubectl apply -k k8s/overlays/testing
    kubectl rollout status deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" --timeout=120s
    echo "[pipeline:deploy-testing] Candidate pod ready in namespace '${TESTING_NAMESPACE}' (https://${APP_TEST_HOST})."
  else
    echo "[pipeline:deploy-testing] No live Kubernetes cluster on this runner; updated k8s/overlays/testing/kustomization.yaml for ArgoCD."
  fi
}

run_validate_testing() {
  ensure_venv_if_needed
  local py
  py=$(resolve_python)

  local tracking_uri
  tracking_uri=$(resolve_mlflow_uri)
  echo "[pipeline:validate-testing] Executing 4-Gate Testing Validation & MLflow @production Promotion (MLFLOW_TRACKING_URI=${tracking_uri})..."
  MLFLOW_TRACKING_URI="${tracking_uri}" "${py}" src/validate_testing_env.py \
    --model-path "${ONNX_OUT}" \
    --metadata-path "${METADATA_OUT}" \
    --report-out "${VALIDATION_REPORT_OUT}"
}

run_promote_production() {
  sync_mlflow_metadata
  local short_sha
  short_sha="${SHORT_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo "${IMAGE_TAG:0:7}")}"
  local commit_and_push="${COMMIT_AND_PUSH:-true}"

  echo "[pipeline:promote-production] Testing validation PASSED! Promoting ${IMAGE_NAME}:${IMAGE_TAG} to PRODUCTION overlays..."
  for kfile in \
    k8s/base/kustomization.yaml \
    k8s/overlays/production/kustomization.yaml \
    k8s/overlays/kind/kustomization.yaml; do
    if [[ -f "${kfile}" ]]; then
      sed -i.bak -E "s|newName: .*|newName: ${IMAGE_NAME}|g" "${kfile}"
      sed -i.bak -E "s|newTag: .*|newTag: \"${IMAGE_TAG}\"|g" "${kfile}"
      sed -i.bak -E "s|app\.kubernetes\.io/version: .*|app.kubernetes.io/version: \"${IMAGE_TAG}\"|g" "${kfile}"
      sed -i.bak -E "s|mlops\.atu\.ie/semver: .*|mlops.atu.ie/semver: \"v${SEMVER}\"|g" "${kfile}"
      sed -i.bak -E "s|mlops\.atu\.ie/model-version: .*|mlops.atu.ie/model-version: \"v${SEMVER}\"|g" "${kfile}"
      rm -f "${kfile}.bak"
      echo "  - Updated ${kfile} -> newName: ${IMAGE_NAME}, newTag: \"${IMAGE_TAG}\""
    fi
  done

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/production >/dev/null
    echo "[pipeline:promote-production] Verified Kustomize overlay k8s/overlays/production renders cleanly."
  fi

  if is_k8s_cluster_reachable; then
    echo "[pipeline:promote-production] Rolling out validated build to Kubernetes namespace '${PRODUCTION_NAMESPACE}'..."
    kubectl create namespace "${PRODUCTION_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    kubectl apply -k k8s/overlays/production
    kubectl rollout status deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" --timeout=120s
    echo "[pipeline:promote-production] Production rollout complete in namespace '${PRODUCTION_NAMESPACE}' (https://${APP_HOST})."
  fi

  if [[ "${commit_and_push}" == "true" ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
    git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"

    if git diff --quiet k8s/ artifacts/reference_data.csv 2>/dev/null; then
      echo "[pipeline:promote-production] No Kustomize manifest changes to commit."
    else
      git add \
        k8s/base/kustomization.yaml \
        k8s/overlays/testing/kustomization.yaml \
        k8s/overlays/production/kustomization.yaml \
        k8s/overlays/kind/kustomization.yaml \
        artifacts/reference_data.csv
      git commit -m "chore(gitops): promote validated ${IMAGE_NAME}:${short_sha} from testing to production [skip ci]" || true
      git push origin "HEAD:${GIT_BRANCH}" || true
    fi
  fi
}

run_gitops_promote() {
  run_deploy_testing
  run_validate_testing
  run_promote_production
}

run_drift_retrain() {
  ensure_venv_if_needed
  local py
  py=$(resolve_python)
  local simulate_drift="${SIMULATE_DRIFT:-true}"
  local trigger_workflow="${TRIGGER_WORKFLOW:-false}"

  run_ensure_artifacts

  local sim_flag=""
  if [[ "${simulate_drift}" == "true" ]]; then
    sim_flag="--simulate-drift"
  fi

  echo "[pipeline:drift] Running Evidently drift detection (SIMULATE_DRIFT=${simulate_drift}, threshold=${DRIFT_THRESHOLD})..."
  local summary_json
  summary_json=$(
    "${py}" src/drift_monitor.py \
      --reference-csv "${REFERENCE_OUT}" \
      --report-html "${REPORT_HTML}" \
      --threshold "${DRIFT_THRESHOLD}" \
      ${sim_flag} \
      --no-exit-code
  )
  echo "${summary_json}"

  local drift_detected drifted_share
  drift_detected=$(
    "${py}" -c "import json, sys; data = json.loads(sys.stdin.read()); print('true' if data.get('drift_detected') else 'false')" <<< "${summary_json}"
  )
  drifted_share=$(
    "${py}" -c "import json, sys; data = json.loads(sys.stdin.read()); print(data.get('drifted_columns_share', 0.0))" <<< "${summary_json}"
  )

  echo "[pipeline:drift] drift_detected=${drift_detected} | drifted_columns_share=${drifted_share}"

  if [[ "${drift_detected}" == "true" ]] && [[ "${trigger_workflow}" == "true" ]]; then
    if command -v gh >/dev/null 2>&1 && [[ -n "${GH_TOKEN:-}" ]]; then
      echo "[pipeline:drift] Drift exceeds threshold! Triggering 2-train-register.yml on ${GIT_BRANCH}..."
      gh workflow run 2-train-register.yml \
        --ref "${GIT_BRANCH}" \
        -f trigger_reason="automated_drift_retrain_share_${drifted_share}"
    elif [[ -n "${GH_TOKEN:-}" ]] && [[ -n "${GITHUB_REPOSITORY:-}" ]]; then
      echo "[pipeline:drift] Triggering 2-train-register.yml via GitHub REST API..."
      curl -fsSL -X POST \
        -H "Accept: application/vnd.github+json" \
        -H "Authorization: Bearer ${GH_TOKEN}" \
        "https://api.github.com/repos/${GITHUB_REPOSITORY}/actions/workflows/2-train-register.yml/dispatches" \
        -d "{\"ref\":\"${GIT_BRANCH}\",\"inputs\":{\"trigger_reason\":\"automated_drift_retrain_share_${drifted_share}\"}}"
    else
      echo "[pipeline:drift] Drift detected, but GH_TOKEN not available to dispatch remote workflow."
    fi
  fi
}

case "${ACTION}" in
  train)
    run_train
    ;;
  ensure-artifacts)
    run_ensure_artifacts
    ;;
  docker-build-push)
    run_docker_build_push
    ;;
  deploy-testing)
    run_deploy_testing
    ;;
  validate-testing)
    run_validate_testing
    ;;
  promote-production)
    run_promote_production
    ;;
  gitops-promote)
    run_gitops_promote
    ;;
  drift-retrain)
    run_drift_retrain
    ;;
  *)
    echo "Usage: bash scripts/pipeline.sh {train|ensure-artifacts|docker-build-push|deploy-testing|validate-testing|promote-production|gitops-promote|drift-retrain}"
    exit 1
    ;;
esac
