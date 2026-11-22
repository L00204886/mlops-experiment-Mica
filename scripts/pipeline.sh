#!/usr/bin/env bash
# ==============================================================================
# Consolidated MLOps Pipeline Executor (scripts/pipeline.sh)
# ==============================================================================
# Subcommands:
#   - select-runner      : Output JSON runner array for GitHub Actions (KinD vs ubuntu-latest)
#   - train              : Stage 2 training, MLflow @testing registration, R2 >= 0.80 gate & ONNX export
#   - ensure-artifacts   : Ensure model.onnx and reference_data.csv exist before container build or drift check
#   - docker-build-push  : Stage 3A multi-stage Docker build and Docker Hub push (v1.2.N-gSHA, v1.2.N, latest)
#   - deploy-testing     : Stage 3B update k8s/overlays/testing image tag & deploy to testing namespace
#   - validate-testing   : Stage 3C run 4-gate validation on testing namespace & promote MLflow -> @production
#   - promote-production : Stage 3D update k8s/overlays/production image tag & commit [skip ci] to main
#   - drift-retrain      : Stage 4 Evidently drift monitor and automated Stage 2 dispatch

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"
load_project_env

ACTION="${1:-help}"

run_select_runner() {
  local mode="${REQUESTED_MODE:-auto}"
  local repo="${GITHUB_REPOSITORY:-${GITHUB_REPO}}"
  local out_val='["ubuntu-latest"]'

  if [[ "${mode}" == "kind-cluster" ]]; then
    out_val='["self-hosted","kind-cluster"]'
  elif [[ "${mode}" == "auto" ]] && command -v gh >/dev/null 2>&1; then
    local online_count
    online_count=$(
      gh api "repos/${repo}/actions/runners" \
        --jq '[.runners[] | select(.status=="online" and ([.labels[].name] | index("kind-cluster")))] | length' 2>/dev/null || echo "0"
    )
    if [[ "${online_count}" -gt 0 ]]; then
      echo "[pipeline:select-runner] In-cluster KinD runner ONLINE (${online_count}) -> routing to kind-cluster."
      out_val='["self-hosted","kind-cluster"]'
    else
      echo "[pipeline:select-runner] In-cluster KinD runner offline -> using ubuntu-latest."
    fi
  fi

  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "runs_on=${out_val}" >> "${GITHUB_OUTPUT}"
  else
    echo "${out_val}"
  fi
}

run_train() {
  ensure_venv_if_needed
  local py tracking_uri
  py=$(resolve_python)

  if [[ ! -f "${CLEAN_CSV}" ]]; then
    echo "[pipeline:train] Cleaned dataset missing at ${CLEAN_CSV}. Running ingestion & cleaning..."
    "${py}" src/data/generate.py --output "${RAW_CSV}" --rows "${DATA_ROWS}" --seed "${RANDOM_SEED}"
    "${py}" src/data/clean.py --input "${RAW_CSV}" --output "${CLEAN_CSV}"
  fi

  tracking_uri=$(resolve_mlflow_uri)
  local ca_env=""
  [[ "${tracking_uri}" == https://* ]] && [[ -f "certs/rootCA.pem" ]] && ca_env="${PWD}/certs/rootCA.pem"
  echo "[pipeline:train] Running Stage 2 training (MLFLOW_TRACKING_URI=${tracking_uri}, R2 gate >= ${MIN_R2})..."
  REQUESTS_CA_BUNDLE="${ca_env:-${REQUESTS_CA_BUNDLE:-}}" MLFLOW_TRACKING_URI="${tracking_uri}" "${py}" src/training/train.py \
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
  sync_mlflow_metadata
}

run_docker_build_push() {
  run_ensure_artifacts
  local semver_tag="v${SEMVER}"

  echo "[pipeline:docker] Building ${IMAGE_NAME}:${IMAGE_TAG}, ${IMAGE_NAME}:${semver_tag}, and ${IMAGE_NAME}:latest..."
  docker build \
    -f docker/Dockerfile \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -t "${IMAGE_NAME}:${semver_tag}" \
    -t "${IMAGE_NAME}:latest" \
    .

  if command -v kind >/dev/null 2>&1 && kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    echo "[pipeline:docker] Loading images into KinD cluster '${CLUSTER_NAME}'..."
    kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${semver_tag}" "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
  fi

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    echo "[pipeline:docker] Logging in to Docker Hub as ${DOCKERHUB_USER_LOWER}..."
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER_LOWER}" --password-stdin
    echo "[pipeline:docker] Pushing ${IMAGE_NAME}:${IMAGE_TAG}, ${IMAGE_NAME}:${semver_tag}, and ${IMAGE_NAME}:latest..."
    docker push "${IMAGE_NAME}:${IMAGE_TAG}"
    docker push "${IMAGE_NAME}:${semver_tag}"
    docker push "${IMAGE_NAME}:latest"
  else
    echo "[pipeline:docker] DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set; skipping remote Docker Hub push."
  fi
}

update_kustomize_version_fields() {
  local kfile="$1"
  [[ -f "${kfile}" ]] || return 0
  sed -i.bak -E "s|newName: .*|newName: ${IMAGE_NAME}|g" "${kfile}"
  sed -i.bak -E "s|newTag: .*|newTag: \"${IMAGE_TAG}\"|g" "${kfile}"
  sed -i.bak -E "s|app\.kubernetes\.io/version: .*|app.kubernetes.io/version: \"${IMAGE_TAG}\"|g" "${kfile}"
  sed -i.bak -E "s|mlops\.atu\.ie/semver: .*|mlops.atu.ie/semver: \"v${SEMVER}\"|g" "${kfile}"
  sed -i.bak -E "s|mlops\.atu\.ie/model-version: .*|mlops.atu.ie/model-version: \"v${SEMVER}\"|g" "${kfile}"
  rm -f "${kfile}.bak"
}

run_deploy_testing() {
  sync_mlflow_metadata
  local commit_and_push="${COMMIT_AND_PUSH:-true}"
  echo "[pipeline:deploy-testing] Updating k8s/overlays/testing/kustomization.yaml -> ${IMAGE_NAME}:${IMAGE_TAG}..."
  update_kustomize_version_fields "k8s/overlays/testing/kustomization.yaml"

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/testing >/dev/null
  fi

  # Commit & push testing overlay first so ArgoCD selfHeal aligns with the candidate rollout
  if [[ "${commit_and_push}" == "true" ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
    git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"
    if ! git diff --quiet k8s/overlays/testing/kustomization.yaml 2>/dev/null; then
      git add k8s/overlays/testing/kustomization.yaml
      git commit -m "chore(gitops): deploy candidate ${IMAGE_NAME}:${IMAGE_TAG} to testing [skip ci]" || true
      git push origin "HEAD:${GIT_BRANCH}" || true
    fi
  fi

  if is_k8s_cluster_reachable; then
    kubectl annotate application "${ARGOCD_TEST_APP_NAME}" -n argocd argocd.argoproj.io/refresh=hard --overwrite >/dev/null 2>&1 || true
    sleep 2
    kubectl create namespace "${TESTING_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    kubectl apply -k k8s/overlays/testing
    kubectl rollout status deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" --timeout=120s
    echo "[pipeline:deploy-testing] Candidate pod ready in namespace '${TESTING_NAMESPACE}' (https://${APP_TEST_HOST})."
  else
    echo "[pipeline:deploy-testing] Updated k8s/overlays/testing/kustomization.yaml for ArgoCD."
  fi
}

run_validate_testing() {
  ensure_venv_if_needed
  local py tracking_uri ca_env=""
  py=$(resolve_python)
  tracking_uri=$(resolve_mlflow_uri)
  [[ "${tracking_uri}" == https://* ]] && [[ -f "certs/rootCA.pem" ]] && ca_env="${PWD}/certs/rootCA.pem"
  echo "[pipeline:validate-testing] Running 4-Gate Testing Validation & MLflow @production Promotion (MLFLOW_TRACKING_URI=${tracking_uri})..."
  SSL_CERT_FILE="${ca_env:-${SSL_CERT_FILE:-}}" REQUESTS_CA_BUNDLE="${ca_env:-${REQUESTS_CA_BUNDLE:-}}" MLFLOW_TRACKING_URI="${tracking_uri}" "${py}" src/training/validate_gate.py \
    --model-path "${ONNX_OUT}" \
    --metadata-path "${METADATA_OUT}" \
    --report-out "${VALIDATION_REPORT_OUT}"
}

run_promote_production() {
  sync_mlflow_metadata
  local commit_and_push="${COMMIT_AND_PUSH:-true}"
  local testing_tag
  testing_tag=$(grep -E 'newTag:' k8s/overlays/testing/kustomization.yaml 2>/dev/null | head -n 1 | awk '{print $2}' | tr -d '"' || true)
  if [[ -n "${testing_tag}" ]]; then
    IMAGE_TAG="${testing_tag}"
  fi

  echo "[pipeline:promote-production] Promoting validated testing tag ${IMAGE_NAME}:${IMAGE_TAG} to PRODUCTION overlay..."
  update_kustomize_version_fields "k8s/overlays/production/kustomization.yaml"

  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/production >/dev/null
  fi

  if [[ "${commit_and_push}" == "true" ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
    git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"

    if ! git diff --quiet k8s/ artifacts/reference_data.csv 2>/dev/null; then
      git add \
        k8s/base/kustomization.yaml \
        k8s/overlays/testing/kustomization.yaml \
        k8s/overlays/production/kustomization.yaml \
        artifacts/reference_data.csv
      git commit -m "chore(gitops): promote validated ${IMAGE_NAME}:${IMAGE_TAG} from testing to production [skip ci]" || true
      git push origin "HEAD:${GIT_BRANCH}" || true
    fi
  fi

  if is_k8s_cluster_reachable; then
    kubectl annotate application "${ARGOCD_APP_NAME}" -n argocd argocd.argoproj.io/refresh=hard --overwrite >/dev/null 2>&1 || true
    sleep 2
    kubectl create namespace "${PRODUCTION_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    kubectl apply -k k8s/overlays/production
    kubectl rollout status deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" --timeout=120s
    echo "[pipeline:promote-production] Production rollout complete in namespace '${PRODUCTION_NAMESPACE}' (https://${APP_HOST})."
  fi
}

run_drift_retrain() {
  ensure_venv_if_needed
  local py simulate_drift trigger_workflow sim_flag summary_json drift_detected drifted_share
  py=$(resolve_python)
  simulate_drift="${SIMULATE_DRIFT:-true}"
  trigger_workflow="${TRIGGER_WORKFLOW:-false}"

  run_ensure_artifacts
  sim_flag=""
  [[ "${simulate_drift}" == "true" ]] && sim_flag="--simulate-drift"

  echo "[pipeline:drift] Running Evidently drift detection (SIMULATE_DRIFT=${simulate_drift}, threshold=${DRIFT_THRESHOLD})..."
  summary_json=$(
    "${py}" src/monitoring/drift_cli.py \
      --reference-csv "${REFERENCE_OUT}" \
      --report-html "${REPORT_HTML}" \
      --threshold "${DRIFT_THRESHOLD}" \
      ${sim_flag} \
      --no-exit-code
  )
  echo "${summary_json}"

  drift_detected=$("${py}" -c "import json, sys; print('true' if json.loads(sys.stdin.read()).get('drift_detected') else 'false')" <<< "${summary_json}")
  drifted_share=$("${py}" -c "import json, sys; print(json.loads(sys.stdin.read()).get('drifted_columns_share', 0.0))" <<< "${summary_json}")
  echo "[pipeline:drift] drift_detected=${drift_detected} | drifted_columns_share=${drifted_share}"

  if [[ "${drift_detected}" == "true" ]] && [[ "${trigger_workflow}" == "true" ]]; then
    local repo="${GITHUB_REPOSITORY:-${GITHUB_REPO}}"
    if command -v gh >/dev/null 2>&1 && [[ -n "${GH_TOKEN:-}" ]]; then
      gh workflow run 2-train-register.yml --ref "${GIT_BRANCH}" -f trigger_reason="automated_drift_retrain_share_${drifted_share}"
    elif [[ -n "${GH_TOKEN:-}" ]]; then
      curl -fsSL -X POST \
        -H "Accept: application/vnd.github+json" \
        -H "Authorization: Bearer ${GH_TOKEN}" \
        "https://api.github.com/repos/${repo}/actions/workflows/2-train-register.yml/dispatches" \
        -d "{\"ref\":\"${GIT_BRANCH}\",\"inputs\":{\"trigger_reason\":\"automated_drift_retrain_share_${drifted_share}\"}}"
    fi
  fi
}

case "${ACTION}" in
  select-runner)      run_select_runner ;;
  train)              run_train ;;
  ensure-artifacts)   run_ensure_artifacts ;;
  docker-build-push)  run_docker_build_push ;;
  deploy-testing)     run_deploy_testing ;;
  validate-testing)   run_validate_testing ;;
  promote-production) run_promote_production ;;
  drift-retrain)      run_drift_retrain ;;
  *)
    echo "Usage: bash scripts/pipeline.sh {select-runner|train|ensure-artifacts|docker-build-push|deploy-testing|validate-testing|promote-production|drift-retrain}"
    exit 1
    ;;
esac
