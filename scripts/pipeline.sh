#!/usr/bin/env bash
# ==============================================================================
# Consolidated MLOps Pipeline Executor (scripts/pipeline.sh)
# ==============================================================================
# Subcommands:
#   - train             : Stage 2 training, MLflow lineage/registry, R2 >= 0.80 gate & ONNX export
#   - ensure-artifacts  : Ensure model.onnx and reference_data.csv exist before container build or drift check
#   - docker-build-push : Stage 3A multi-stage Docker build and optional Docker Hub push
#   - gitops-promote    : Stage 3B Kustomize tag update, validation, and [skip ci] commit
#   - drift-retrain     : Stage 4 Evidently drift monitor and automated Stage 2 dispatch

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
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse HEAD 2>/dev/null || echo latest)}"
MLFLOW_HOST="${MLFLOW_HOST:-mlflow.localtest.me}"
INGRESS_HTTP_PORT="${INGRESS_HTTP_PORT:-8080}"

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
  elif curl -fsS --max-time 2 "http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT}/health" >/dev/null 2>&1; then
    echo "http://${MLFLOW_HOST}:${INGRESS_HTTP_PORT}"
  else
    echo "./mlruns"
  fi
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
  MLFLOW_TRACKING_URI="${tracking_uri}" "${py}" src/train.py \
    --input "${CLEAN_CSV}" \
    --onnx-out "${ONNX_OUT}" \
    --reference-out "${REFERENCE_OUT}" \
    --min-r2 "${MIN_R2}"
}

run_ensure_artifacts() {
  if [[ ! -f "${ONNX_OUT}" ]] || [[ ! -f "${REFERENCE_OUT}" ]]; then
    echo "[pipeline:ensure-artifacts] Missing ${ONNX_OUT} or ${REFERENCE_OUT}. Running training pipeline..."
    run_train
  else
    echo "[pipeline:ensure-artifacts] Found existing ${ONNX_OUT} and ${REFERENCE_OUT}."
  fi
}

run_docker_build_push() {
  run_ensure_artifacts

  echo "[pipeline:docker] Building ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest..."
  docker build \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -t "${IMAGE_NAME}:latest" \
    .

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    local user_lower
    user_lower=$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')
    echo "[pipeline:docker] Logging in to Docker Hub as ${user_lower}..."
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${user_lower}" --password-stdin
    echo "[pipeline:docker] Pushing ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest..."
    docker push "${IMAGE_NAME}:${IMAGE_TAG}"
    docker push "${IMAGE_NAME}:latest"
  else
    echo "[pipeline:docker] DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set; skipping remote Docker Hub push."
  fi
}

run_gitops_promote() {
  local short_sha
  short_sha="${SHORT_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo "${IMAGE_TAG:0:7}")}"
  local commit_and_push="${COMMIT_AND_PUSH:-true}"

  for kfile in k8s/base/kustomization.yaml k8s/overlays/kind/kustomization.yaml; do
    if [[ -f "${kfile}" ]]; then
      sed -i.bak -E "s|newName: .*|newName: ${IMAGE_NAME}|g" "${kfile}"
      sed -i.bak -E "s|newTag: .*|newTag: \"${IMAGE_TAG}\"|g" "${kfile}"
      rm -f "${kfile}.bak"
      echo "[pipeline:gitops] Updated ${kfile} -> newName: ${IMAGE_NAME}, newTag: \"${IMAGE_TAG}\""
    fi
  done

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/kind >/dev/null
    echo "[pipeline:gitops] Verified Kustomize overlay k8s/overlays/kind renders cleanly."
  fi

  if [[ "${commit_and_push}" == "true" ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
    git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"

    if git diff --quiet k8s/ artifacts/reference_data.csv 2>/dev/null; then
      echo "[pipeline:gitops] No Kustomize manifest changes to commit."
    else
      git add k8s/base/kustomization.yaml k8s/overlays/kind/kustomization.yaml artifacts/reference_data.csv
      git commit -m "chore(gitops): promote ${IMAGE_NAME}:${short_sha} via Kustomize [skip ci]" || true
      git push origin HEAD:main || true
    fi
  fi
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
      echo "[pipeline:drift] Drift exceeds threshold! Triggering 2-train-register.yml on main..."
      gh workflow run 2-train-register.yml \
        --ref main \
        -f trigger_reason="automated_drift_retrain_share_${drifted_share}"
    elif [[ -n "${GH_TOKEN:-}" ]] && [[ -n "${GITHUB_REPOSITORY:-}" ]]; then
      echo "[pipeline:drift] Triggering 2-train-register.yml via GitHub REST API..."
      curl -fsSL -X POST \
        -H "Accept: application/vnd.github+json" \
        -H "Authorization: Bearer ${GH_TOKEN}" \
        "https://api.github.com/repos/${GITHUB_REPOSITORY}/actions/workflows/2-train-register.yml/dispatches" \
        -d "{\"ref\":\"main\",\"inputs\":{\"trigger_reason\":\"automated_drift_retrain_share_${drifted_share}\"}}"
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
  gitops-promote)
    run_gitops_promote
    ;;
  drift-retrain)
    run_drift_retrain
    ;;
  *)
    echo "Usage: bash scripts/pipeline.sh {train|ensure-artifacts|docker-build-push|gitops-promote|drift-retrain}"
    exit 1
    ;;
esac
