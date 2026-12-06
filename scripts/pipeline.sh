#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Consolidated MLOps Pipeline Executor (scripts/pipeline.sh)
# ==============================================================================
# Purpose & Context:
#   Consolidated MLOps & Relay CI/CD executor invoked identically by `Makefile`
#   both locally and across GitHub Actions Workflows 1-4.
# Inputs:
#   Subcommand `$1` plus `.env` config, artifacts, and optional CI overrides (`DOCKER_PLATFORMS`,
#   `EXPLICIT_IMAGE_TAG`, `RELAY_IMAGE_TAG`, `COMMIT_AND_PUSH`, `TRIGGER_REASON`, `DEFER_PRODUCTION_ALIAS`).
# Outputs:
#   Processed CSVs, ONNX artifacts, multi-arch Docker images, updated `origin/gitops` commits,
#   and validation/drift JSON/HTML reports.
# Dependencies:
#   bash, python3, docker (with buildx for multi-arch), git, curl, optional kubectl, kind, gh.
#
# Subcommands:
#   - ingest-clean        : Stage 1 raw synthesis (`generate.py`) + Pandera cleaning (`clean.py`)
#   - select-runner       : Output JSON runner array for GitHub Actions (`kind-cluster` vs `ubuntu-latest`)
#   - train               : Stage 2 training, MLflow `@candidate` staging, R2 >= 0.80 gate & ONNX export
#   - ensure-artifacts    : Ensure model.onnx and reference_data.csv exist before container build/drift check
#   - docker-build-push   : Stage 3A slim multi-arch Docker build + Docker Hub OCI manifest verification
#   - deploy-testing      : Stage 3B push candidate `newTag` to `gitops` (`k8s/overlays/testing`) & deploy
#   - validate-testing    : Stage 3C run 5-check validation on `testing` & align MLflow `@testing`
#   - promote-production  : Stage 3D promote validated `newTag` to `gitops` (`production`) & flip `@production`
#   - verify-manifest     : Verify remote Docker Hub OCI manifest contains all required OS/CPU platforms
#   - relay-build-push    : Stage 4R-A build multi-arch `Dockerfile.relay` & push `v<RELAY_VERSION>-gSHA`
#   - relay-deploy-gitops : Stage 4R-B update `k8s/relay/` on `gitops` & verify ArgoCD live health
#   - drift-check         : Stage 4 offline Evidently HTML drift report (`artifacts/drift_report.html`)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"
load_project_env

ACTION="${1:-help}"

# ==============================================================================
# 1. Shared Kustomize & GitOps Helpers
# ==============================================================================
# Purpose: Extracts the active `newTag` string from a Kustomize `kustomization.yaml`.
# Args:    $1 - Path to `kustomization.yaml`.
# Returns (stdout): Tag string with quotes stripped (empty when absent).
read_overlay_tag() {
  local kfile="$1"
  [[ -f "${kfile}" ]] || return 0
  awk '/newTag:/ {gsub(/"/, "", $2); print $2; exit}' "${kfile}" 2>/dev/null || true
}

# Purpose: Stamps `IMAGE_NAME`, `tag_val`, and matching `vX.Y.Z` SemVer labels 1:1 into a Kustomize overlay.
# Args:    $1 - Path to `kustomization.yaml`; $2 - Optional release tag override (default: `${IMAGE_TAG}`).
# Side Effects: Rewrites file in place and removes temporary `.bak` backup.
update_kustomize_version_fields() {
  local kfile="$1"
  local tag_val="${2:-${IMAGE_TAG}}"
  local semver_val="v${SEMVER}"
  [[ -f "${kfile}" ]] || return 0
  if [[ "${tag_val}" =~ ^v([0-9]+\.[0-9]+\.[0-9]+) ]]; then
    semver_val="v${BASH_REMATCH[1]}"
  fi
  sed -i.bak -E \
    -e "s|newName: .*|newName: ${IMAGE_NAME}|g" \
    -e "s|newTag: .*|newTag: \"${tag_val}\"|g" \
    -e "s|app\.kubernetes\.io/version: .*|app.kubernetes.io/version: \"${tag_val}\"|g" \
    -e "s|mlops\.atu\.ie/semver: .*|mlops.atu.ie/semver: \"${semver_val}\"|g" \
    -e "s|mlops\.atu\.ie/model-version: .*|mlops.atu.ie/model-version: \"${semver_val}\"|g" \
    "${kfile}"
  rm -f "${kfile}.bak"
}

# Purpose: Verifies `<repo>:<tag>` exists remotely on Docker Hub (or locally if `req_platforms`
#          is empty) and contains every required `os/arch` in its OCI manifest index.
# Args:    $1 - Repo (`owner/name`); $2 - Tag; $3 - Optional comma-separated platforms (e.g. `linux/amd64,linux/arm64`).
# Retries: Up to 4 attempts (`1.5s` backoff, `5s` socket timeout) to absorb Docker Hub propagation lag.
# Failures: Exits 1 when any required platform is missing or manifest lookup fails.
verify_remote_image_manifest() {
  local repo="$1" tag="$2" req_platforms="${3:-}"
  if [[ -z "${req_platforms}" ]] && docker image inspect "${repo}:${tag}" >/dev/null 2>&1; then
    return 0
  fi
  python3 - "${repo}" "${tag}" "${req_platforms}" <<'PY'
import json, sys, time, urllib.request

repo, tag, raw_req = sys.argv[1], sys.argv[2], sys.argv[3]
required = {p.strip() for p in raw_req.split(",") if p.strip()}
accept = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
])

last_err = "unknown error"
for attempt in range(4):
    try:
        tok_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
        tok = json.loads(urllib.request.urlopen(tok_url, timeout=5).read())["token"]
        req = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}",
            headers={"Authorization": f"Bearer {tok}", "Accept": accept},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read())

        if not required:
            sys.exit(0)

        found = set()
        if isinstance(data.get("manifests"), list):
            for m in data["manifests"]:
                plat = m.get("platform") or {}
                os_name, arch = plat.get("os"), plat.get("architecture")
                if os_name and arch and arch != "unknown":
                    found.add(f"{os_name}/{arch}")
        elif isinstance(data.get("config"), dict) and data["config"].get("digest"):
            cfg_req = urllib.request.Request(
                f"https://registry-1.docker.io/v2/{repo}/blobs/{data['config']['digest']}",
                headers={"Authorization": f"Bearer {tok}"},
            )
            with urllib.request.urlopen(cfg_req, timeout=5) as cr:
                cfg = json.loads(cr.read())
            if cfg.get("os") and cfg.get("architecture"):
                found.add(f"{cfg['os']}/{cfg['architecture']}")

        missing = sorted(required - found)
        if not missing:
            print(f"[pipeline:manifest] Verified {repo}:{tag} platforms: {sorted(found)}")
            sys.exit(0)
        last_err = f"missing platform(s) {missing} in {repo}:{tag} (found: {sorted(found)})"
    except Exception as exc:
        last_err = str(exc)
    if attempt < 3:
        time.sleep(1.5)

print(f"[pipeline:manifest] ERROR: Remote manifest check failed for {repo}:{tag}: {last_err}", file=sys.stderr)
sys.exit(1)
PY
}

# Purpose: Synchronizes `k8s/base` + `k8s/overlays` from `main` into an isolated `origin/${GITOPS_BRANCH}`
#          git worktree while preserving existing `testing`/`production` tags across stages.
# Args:    $1 - Target environment (`testing` or `production`).
# Env:     `EXPLICIT_IMAGE_TAG`, `DOCKER_PLATFORMS`, `COMMIT_AND_PUSH` (`true`/`false`).
# Side Effects: Pushes `gitops` branch commit, triggers ArgoCD hard-refresh & applies if cluster reachable.
sync_gitops_overlay() {
  local env="$1" root_dir="." wt_dir="" prev_test_tag="" prev_prod_tag=""
  local app_name="${ARGOCD_APP_NAME}" ns="${PRODUCTION_NAMESPACE}" host="${APP_HOST}"
  [[ "${env}" == "testing" ]] && { app_name="${ARGOCD_TEST_APP_NAME}"; ns="${TESTING_NAMESPACE}"; host="${APP_TEST_HOST}"; }

  if [[ -n "${EXPLICIT_IMAGE_TAG:-}" ]]; then
    IMAGE_TAG="${EXPLICIT_IMAGE_TAG}"
    derive_semver_from_tag "${IMAGE_TAG}"
    if ! verify_remote_image_manifest "${IMAGE_NAME}" "${IMAGE_TAG}" "${DOCKER_PLATFORMS:-}"; then
      echo "[pipeline:${env}] ERROR: Explicit tag '${IMAGE_NAME}:${IMAGE_TAG}' failed manifest verification; aborting GitOps update to prevent ImagePullBackOff." >&2
      exit 1
    fi
  elif [[ "${env}" == "testing" ]] && [[ -n "${DOCKER_PLATFORMS:-}" ]]; then
    if ! verify_remote_image_manifest "${IMAGE_NAME}" "${IMAGE_TAG}" "${DOCKER_PLATFORMS}"; then
      echo "[pipeline:${env}] ERROR: Candidate '${IMAGE_NAME}:${IMAGE_TAG}' failed multi-arch verification (${DOCKER_PLATFORMS}); aborting GitOps update to prevent ImagePullBackOff." >&2
      exit 1
    fi
  fi

  # Check out `origin/gitops` in a temporary detached `git worktree` so Stage 3B/3D commits
  # never pollute `main` or trigger infinite GitHub Actions push loops.
  if [[ "${COMMIT_AND_PUSH:-true}" == "true" ]] && git fetch origin "${GITOPS_BRANCH}" >/dev/null 2>&1; then
    wt_dir=$(mktemp -d "${TMPDIR:-/tmp}/mica-gitops-XXXXXX")
    trap '[[ -n "${wt_dir:-}" ]] && { git worktree remove --force "${wt_dir}" >/dev/null 2>&1 || rm -rf "${wt_dir}"; }; trap - RETURN' RETURN
    git worktree add --detach "${wt_dir}" FETCH_HEAD >/dev/null 2>&1

    # Capture active `testing` & Last Known Good `production` tags on `gitops` before syncing YAML structure from `main`.
    prev_test_tag=$(read_overlay_tag "${wt_dir}/k8s/overlays/testing/kustomization.yaml")
    prev_prod_tag=$(read_overlay_tag "${wt_dir}/k8s/overlays/production/kustomization.yaml")

    rm -rf "${wt_dir}/k8s/base" "${wt_dir}/k8s/overlays"
    mkdir -p "${wt_dir}/k8s"
    cp -R k8s/base k8s/overlays "${wt_dir}/k8s/"
    root_dir="${wt_dir}"
  else
    prev_test_tag=$(read_overlay_tag "${root_dir}/k8s/overlays/testing/kustomization.yaml")
    prev_prod_tag=$(read_overlay_tag "${root_dir}/k8s/overlays/production/kustomization.yaml")
  fi

  if [[ "${env}" == "testing" ]]; then
    # Keep `production` pinned to its Last Known Good tag while `testing` evaluates the candidate.
    if [[ -n "${prev_prod_tag}" ]] && [[ "${prev_prod_tag}" != "latest" ]]; then
      update_kustomize_version_fields "${root_dir}/k8s/overlays/production/kustomization.yaml" "${prev_prod_tag}"
    fi
  elif [[ "${env}" == "production" ]]; then
    if [[ -n "${prev_test_tag}" ]] && [[ "${prev_test_tag}" != "latest" ]]; then
      update_kustomize_version_fields "${root_dir}/k8s/overlays/testing/kustomization.yaml" "${prev_test_tag}"
      [[ -z "${EXPLICIT_IMAGE_TAG:-}" ]] && IMAGE_TAG="${prev_test_tag}"
    fi
    derive_semver_from_tag "${IMAGE_TAG}"
  fi

  update_kustomize_version_fields "${root_dir}/k8s/overlays/${env}/kustomization.yaml" "${IMAGE_TAG}"
  command -v kubectl >/dev/null 2>&1 && kubectl kustomize "${root_dir}/k8s/overlays/${env}" >/dev/null

  if [[ -n "${wt_dir}" ]]; then
    git -C "${wt_dir}" add -A
    git -C "${wt_dir}" diff --cached --quiet || {
      git -C "${wt_dir}" \
        -c user.name="${GIT_AUTHOR_NAME:-github-actions[bot]}" \
        -c user.email="${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}" \
        commit -m "chore(gitops): deploy ${IMAGE_NAME}:${IMAGE_TAG} to ${env}" >/dev/null
      git -C "${wt_dir}" push origin "HEAD:refs/heads/${GITOPS_BRANCH}" || true
    }
  fi

  if is_k8s_cluster_reachable; then
    # Force ArgoCD hard-refresh before applying so `selfHeal` matches the rollout immediately.
    kubectl annotate application "${app_name}" -n argocd argocd.argoproj.io/refresh=hard --overwrite >/dev/null 2>&1 || true
    kubectl create namespace "${ns}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    kubectl apply -k "${root_dir}/k8s/overlays/${env}"
    kubectl rollout status deployment/donegal-mica-api -n "${ns}" --timeout=120s
    echo "[pipeline:${env}] Ready in '${ns}' (https://${host}) -> ${IMAGE_NAME}:${IMAGE_TAG}"
  else
    echo "[pipeline:${env}] Synced k8s/overlays/${env} (${IMAGE_NAME}:${IMAGE_TAG}) to '${GITOPS_BRANCH}'."
  fi
}

# ==============================================================================
# 2. Stages 1 & 2: Ingestion/Cleaning, Hybrid Runner Routing & Training
# ==============================================================================
# Stage 1: Synthesizes raw Donegal Mica records (`generate.py` — harvesting live `production` pod logs on drift)
# and enforces leakage drop + Pandera contract (`clean.py`).
run_ingest_clean() {
  ensure_venv_if_needed
  local py cohort="${DRIFT_COHORT_ROWS:-0}" live_args=()
  py=$(resolve_python)
  if [[ "${TRIGGER_REASON:-}" == *drift* ]] || [[ "${INGEST_LIVE_LOGS:-false}" == "true" ]]; then
    [[ "${cohort}" -eq 0 ]] && cohort=120
    live_args=(--ingest-live-logs --max-live-rows "${DRIFT_WINDOW_SIZE}")
  fi
  "${py}" src/data/generate.py \
    --output "${RAW_CSV}" \
    --rows "${DATA_ROWS}" \
    --seed "${RANDOM_SEED}" \
    --drift-cohort "${cohort}" \
    "${live_args[@]+"${live_args[@]}"}"
  "${py}" src/data/clean.py --input "${RAW_CSV}" --output "${CLEAN_CSV}"
}

# Purpose: Resolves GitHub Actions `runs-on` JSON array (`kind-cluster` when online, else `ubuntu-latest`)
#          and exports `runs_on` to `GITHUB_OUTPUT` (or stdout locally).
# Env:     `REQUESTED_MODE` (`auto|kind-cluster|ubuntu-latest`), `GH_TOKEN` / `gh` CLI auth.
# Fallbacks: Safely falls back to `["ubuntu-latest"]` if `gh` fails or no self-hosted KinD runner is online.
run_select_runner() {
  local mode="${REQUESTED_MODE:-auto}"
  local repo="${GITHUB_REPOSITORY:-${GITHUB_REPO}}"
  local out_val='["ubuntu-latest"]'

  # Prefer the in-cluster KinD runner pod when online so MLflow calls stay local;
  # otherwise fall back cleanly to `ubuntu-latest`.
  if [[ "${mode}" == "kind-cluster" ]]; then
    out_val='["self-hosted","kind-cluster"]'
  elif [[ "${mode}" == "auto" ]] && command -v gh >/dev/null 2>&1; then
    local online_count="0"
    online_count=$(
      gh api "repos/${repo}/actions/runners" \
        --jq '[.runners[] | select(.status=="online" and ([.labels[].name] | index("kind-cluster")))] | length' 2>/dev/null
    ) || online_count="0"
    [[ "${online_count}" =~ ^[0-9]+$ ]] || online_count="0"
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

# Purpose: Executes Stage 2 training: verifies cleaned dataset, computes published version floor,
#          runs `train.py` (`R2 >= MIN_R2`), and logs `@candidate` + ONNX into MLflow.
# Env:     `TRIGGER_REASON`, `MIN_MODEL_VER`, `MIN_R2`, `MLFLOW_TRACKING_SERVER_CERT_PATH`.
run_train() {
  ensure_venv_if_needed
  local py floor="0"
  py=$(resolve_python)

  if [[ ! -f "${CLEAN_CSV}" ]] || [[ "${TRIGGER_REASON:-}" == *drift* ]]; then
    echo "[pipeline:train] Generating & cleaning dataset for training (TRIGGER_REASON=${TRIGGER_REASON:-default})..."
    run_ingest_clean
  fi

  # Pass `certs/rootCA.pem` via MLflow's native `MLFLOW_TRACKING_SERVER_CERT_PATH` so HTTPS is verified without touching public SSL CAs.
  resolve_mlflow_tls_env
  floor=$(resolve_published_version_floor)
  echo "[pipeline:train] Running Stage 2 training (MLFLOW_TRACKING_URI=${MLFLOW_URI}, R2 gate >= ${MIN_R2}, published floor=${floor})..."
  MIN_MODEL_VER="${MIN_MODEL_VER:-${floor}}" MLFLOW_TRACKING_SERVER_CERT_PATH="${MLFLOW_CA:-${MLFLOW_TRACKING_SERVER_CERT_PATH:-}}" MLFLOW_TRACKING_URI="${MLFLOW_URI}" "${py}" src/training/train.py \
    --input "${CLEAN_CSV}" \
    --onnx-out "${ONNX_OUT}" \
    --reference-out "${REFERENCE_OUT}" \
    --min-r2 "${MIN_R2}"
}

# Purpose: Lazily executes `run_train` when `model.onnx` or `reference_data.csv` is missing,
#          then aligns `model_metadata.json` SHA-256 and release metadata.
run_ensure_artifacts() {
  if [[ ! -f "${ONNX_OUT}" ]] || [[ ! -f "${REFERENCE_OUT}" ]]; then
    echo "[pipeline:ensure-artifacts] Missing ${ONNX_OUT} or ${REFERENCE_OUT}. Running training pipeline..."
    run_train
  else
    echo "[pipeline:ensure-artifacts] Found existing ${ONNX_OUT} and ${REFERENCE_OUT}."
  fi
  sync_mlflow_metadata
}

# ==============================================================================
# 3. Stage 3: Slim Container Build, `testing` Gate & `production` Promotion
# ==============================================================================
# Purpose: Stage 3A: Builds slim ONNX serving container (`v1.2.N-gSHA`, `v1.2.N`, `latest`), loads
#          into local KinD if present, pushes multi-arch to Docker Hub when credentials are set,
#          and runs `verify_remote_image_manifest`.
# Env:     `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `DOCKER_PLATFORMS`, `BUILDX_BUILDER`.
# Notes:   Automatically bootstraps `mica-multiarch` buildx driver locally if multi-arch requested.
run_docker_build_push() {
  run_ensure_artifacts
  local semver_tag="v${SEMVER}"
  local platforms="${DOCKER_PLATFORMS:-linux/amd64,linux/arm64}"

  # Native-arch local build tagged `IMAGE_TAG`, `vX.Y.N`, and `latest` (reused by all non-buildx paths).
  _docker_build_local() {
    docker build \
      -f docker/Dockerfile \
      -t "${IMAGE_NAME}:${IMAGE_TAG}" \
      -t "${IMAGE_NAME}:${semver_tag}" \
      -t "${IMAGE_NAME}:latest" \
      .
  }

  # Build native-arch image and pre-load KinD when running locally so pods start immediately.
  if kind_cluster_exists; then
    echo "[pipeline:docker] Building local image and loading into KinD cluster '${CLUSTER_NAME}'..."
    _docker_build_local
    kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${semver_tag}" "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
  fi

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    echo "[pipeline:docker] Logging in to Docker Hub as ${DOCKERHUB_USER_LOWER}..."
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER_LOWER}" --password-stdin

    # Capture `docker buildx inspect` into a variable instead of piping to `grep -q`
    # so `set -o pipefail` never false-negatives on `SIGPIPE` (`exit 141`).
    local inspect_out="" builder_args=()
    [[ -n "${BUILDX_BUILDER:-}" ]] && builder_args=(--builder "${BUILDX_BUILDER}")
    inspect_out=$(docker buildx inspect "${builder_args[@]}" 2>/dev/null || true)
    if [[ "${platforms}" == *,* ]] && [[ ! "${inspect_out}" =~ Driver:[[:space:]]*docker-container ]]; then
      echo "[pipeline:docker] Bootstrapping multi-arch buildx docker-container builder ('mica-multiarch')..."
      docker buildx use mica-multiarch >/dev/null 2>&1 || \
        docker buildx create --name mica-multiarch --driver docker-container --use --bootstrap >/dev/null
      builder_args=()
      inspect_out=$(docker buildx inspect 2>/dev/null || true)
    fi

    if [[ "${inspect_out}" =~ Driver:[[:space:]]*docker-container ]]; then
      echo "[pipeline:docker] Building & pushing multi-arch (${platforms}) tags ${IMAGE_NAME}:{${IMAGE_TAG},${semver_tag},latest}..."
      docker buildx build \
        "${builder_args[@]}" \
        --platform "${platforms}" \
        --cache-from "type=registry,ref=${IMAGE_NAME}:buildcache" \
        --cache-to "type=registry,ref=${IMAGE_NAME}:buildcache,mode=max" \
        --push \
        -f docker/Dockerfile \
        -t "${IMAGE_NAME}:${IMAGE_TAG}" \
        -t "${IMAGE_NAME}:${semver_tag}" \
        -t "${IMAGE_NAME}:latest" \
        .
      verify_remote_image_manifest "${IMAGE_NAME}" "${IMAGE_TAG}" "${platforms}"
    elif [[ "${platforms}" == *,* ]]; then
      echo "[pipeline:docker] ERROR: Multi-arch platforms (${platforms}) requested, but no 'docker-container' buildx builder is active." >&2
      echo "${inspect_out}" >&2
      exit 1
    else
      docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1 || _docker_build_local
      docker push "${IMAGE_NAME}:${IMAGE_TAG}"
      docker push "${IMAGE_NAME}:${semver_tag}"
      docker push "${IMAGE_NAME}:latest"
      verify_remote_image_manifest "${IMAGE_NAME}" "${IMAGE_TAG}" "${platforms}"
    fi
  else
    docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1 || _docker_build_local
    echo "[pipeline:docker] DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set; skipping remote Docker Hub push."
  fi
}

# Purpose: Stage 3B: Syncs metadata and deploys candidate `newTag` to `gitops` (`k8s/overlays/testing`).
run_deploy_testing() {
  sync_mlflow_metadata
  sync_gitops_overlay "testing"
}

# Purpose: Stage 3C: Runs 5-check validation gate against `testing` (`validate_gate.py`)
#          and promotes `@testing` (deferring `@production` if `DEFER_PRODUCTION_ALIAS=true`).
run_validate_testing() {
  ensure_venv_if_needed
  local py
  py=$(resolve_python)
  resolve_mlflow_tls_env
  echo "[pipeline:validate-testing] Running 5-Check Testing Validation & MLflow @production Promotion (MLFLOW_TRACKING_URI=${MLFLOW_URI})..."
  # Pass local CA to both Python `urllib` (`SSL_CERT_FILE`) and MLflow (`MLFLOW_TRACKING_SERVER_CERT_PATH`).
  SSL_CERT_FILE="${MLFLOW_CA:-${SSL_CERT_FILE:-}}" MLFLOW_TRACKING_SERVER_CERT_PATH="${MLFLOW_CA:-${MLFLOW_TRACKING_SERVER_CERT_PATH:-}}" MLFLOW_TRACKING_URI="${MLFLOW_URI}" "${py}" src/training/validate_gate.py \
    --model-path "${ONNX_OUT}" \
    --metadata-path "${METADATA_OUT}" \
    --report-out "${VALIDATION_REPORT_OUT}"
}

# Purpose: Stage 3D: Promotes validated `testing` `newTag` to `gitops` (`k8s/overlays/production`),
#          waits across every replica IP before flipping `@production`, and updates `:production` alias tag.
run_promote_production() {
  sync_mlflow_metadata
  sync_gitops_overlay "production"

  ensure_venv_if_needed
  local py
  py=$(resolve_python)
  resolve_mlflow_tls_env
  EXPLICIT_IMAGE_TAG="${IMAGE_TAG}" SSL_CERT_FILE="${MLFLOW_CA:-${SSL_CERT_FILE:-}}" MLFLOW_TRACKING_SERVER_CERT_PATH="${MLFLOW_CA:-${MLFLOW_TRACKING_SERVER_CERT_PATH:-}}" MLFLOW_TRACKING_URI="${MLFLOW_URI}" "${py}" src/training/validate_gate.py \
    --finalize-production \
    --metadata-path "${METADATA_OUT}"

  # Maintain `:production` channel alias on Docker Hub pointing to the Last Known Good Container.
  if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]] && docker buildx version >/dev/null 2>&1; then
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER_LOWER}" --password-stdin >/dev/null 2>&1 || true
    docker buildx imagetools create -t "${IMAGE_NAME}:production" "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1 && \
      echo "[pipeline:production] Updated Docker Hub last-known-good alias ${IMAGE_NAME}:production -> ${IMAGE_TAG}" || true
  fi
}

# ==============================================================================
# 4. Stage 4: Offline Evidently HTML Drift Report (`make drift-check`)
# ==============================================================================
# Purpose: Stage 4: Generates standalone Evidently `DataDriftPreset` HTML report (`artifacts/drift_report.html`).
# Notes:   Live continuous retraining is triggered by Grafana's `MicaDataDriftAutoHeal` alert -> relay.
run_drift_check() {
  ensure_venv_if_needed
  local py sim_flag=""
  py=$(resolve_python)
  run_ensure_artifacts
  [[ "${SIMULATE_DRIFT:-true}" == "true" ]] && sim_flag="--simulate-drift"

  echo "[pipeline:drift] Generating Evidently HTML drift report (SIMULATE_DRIFT=${SIMULATE_DRIFT:-true}, threshold=${DRIFT_THRESHOLD})..."
  "${py}" src/monitoring/drift_cli.py \
    --reference-csv "${REFERENCE_OUT}" \
    --report-html "${REPORT_HTML}" \
    --threshold "${DRIFT_THRESHOLD}" \
    ${sim_flag} \
    --no-exit-code
}

# Purpose: Stamps `k8s/relay/kustomization.yaml` image name, `newTag`, and component version label.
# Args:    $1 - Path to `k8s/relay/kustomization.yaml`; $2 - Target Docker tag (`v<RELAY_VERSION>-g<sha7>`).
update_relay_kustomize_fields() {
  local kfile="$1"
  local tag_val="$2"
  [[ -f "${kfile}" ]] || return 0
  sed -i.bak -E \
    -e "s|^([[:space:]]*-[[:space:]]*name:[[:space:]]*)[^[:space:]]+|\\1${RELAY_IMAGE_NAME}|g" \
    -e "s|newName: .*|newName: ${RELAY_IMAGE_NAME}|g" \
    -e "s|newTag: .*|newTag: \"${tag_val}\"|g" \
    -e "s|app\.kubernetes\.io/version: .*|app.kubernetes.io/version: \"${tag_val}\"|g" \
    "${kfile}"
  rm -f "${kfile}.bak"
}

# Purpose: Builds & pushes multi-arch `docker/Dockerfile.relay` (`v<RELAY_VERSION>-g<sha7>`,
#          `v<RELAY_VERSION>`, `latest`), loads into KinD when present, and verifies OCI manifest.
# Env:     `RELAY_VERSION`, `RELAY_IMAGE_NAME`, `RELAY_IMAGE_TAG`, `DOCKER_PLATFORMS`, `DOCKERHUB_*`.
run_relay_build_push() {
  local relay_ver="${RELAY_VERSION}"
  local semver_tag="v${relay_ver}"
  local relay_tag="${RELAY_IMAGE_TAG:-v${relay_ver}-g${SHORT_SHA}}"
  local platforms="${DOCKER_PLATFORMS:-linux/amd64,linux/arm64}"

  _relay_build_local() {
    docker build \
      --build-arg RELAY_VERSION="${relay_ver}" \
      -f docker/Dockerfile.relay \
      -t "${RELAY_IMAGE_NAME}:${relay_tag}" \
      -t "${RELAY_IMAGE_NAME}:${semver_tag}" \
      -t "${RELAY_IMAGE_NAME}:latest" \
      .
  }

  if kind_cluster_exists; then
    echo "[pipeline:relay-docker] Building local relay image and loading into '${CLUSTER_NAME}'..."
    _relay_build_local
    kind load docker-image "${RELAY_IMAGE_NAME}:${relay_tag}" "${RELAY_IMAGE_NAME}:${semver_tag}" "${RELAY_IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"
  fi

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    echo "[pipeline:relay-docker] Logging in to Docker Hub as ${DOCKERHUB_USER_LOWER}..."
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER_LOWER}" --password-stdin

    local inspect_out="" builder_args=()
    [[ -n "${BUILDX_BUILDER:-}" ]] && builder_args=(--builder "${BUILDX_BUILDER}")
    inspect_out=$(docker buildx inspect "${builder_args[@]}" 2>/dev/null || true)
    if [[ "${platforms}" == *,* ]] && [[ ! "${inspect_out}" =~ Driver:[[:space:]]*docker-container ]]; then
      docker buildx use mica-multiarch >/dev/null 2>&1 || \
        docker buildx create --name mica-multiarch --driver docker-container --use --bootstrap >/dev/null
      builder_args=()
      inspect_out=$(docker buildx inspect 2>/dev/null || true)
    fi

    if [[ "${inspect_out}" =~ Driver:[[:space:]]*docker-container ]]; then
      echo "[pipeline:relay-docker] Building & pushing multi-arch (${platforms}) ${RELAY_IMAGE_NAME}:{${relay_tag},${semver_tag},latest}..."
      docker buildx build \
        "${builder_args[@]}" \
        --platform "${platforms}" \
        --build-arg RELAY_VERSION="${relay_ver}" \
        --push \
        -f docker/Dockerfile.relay \
        -t "${RELAY_IMAGE_NAME}:${relay_tag}" \
        -t "${RELAY_IMAGE_NAME}:${semver_tag}" \
        -t "${RELAY_IMAGE_NAME}:latest" \
        .
      verify_remote_image_manifest "${RELAY_IMAGE_NAME}" "${relay_tag}" "${platforms}"
    else
      docker image inspect "${RELAY_IMAGE_NAME}:${relay_tag}" >/dev/null 2>&1 || _relay_build_local
      docker push "${RELAY_IMAGE_NAME}:${relay_tag}"
      docker push "${RELAY_IMAGE_NAME}:${semver_tag}"
      docker push "${RELAY_IMAGE_NAME}:latest"
      verify_remote_image_manifest "${RELAY_IMAGE_NAME}" "${relay_tag}" "${platforms}"
    fi
  else
    docker image inspect "${RELAY_IMAGE_NAME}:${relay_tag}" >/dev/null 2>&1 || _relay_build_local
    echo "[pipeline:relay-docker] DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set; skipped remote push."
  fi
}

# Purpose: Updates ONLY `k8s/relay/` on `origin/${GITOPS_BRANCH}` so ArgoCD reconciles `donegal-mica-relay`
#          without disturbing `k8s/overlays/*`, then verifies `/health` (`version`) and `/metrics`.
# Timeouts: Up to 90s (`45 x 2s`) HTTP Service poll when executed on zero-RBAC in-cluster runner.
run_relay_deploy_gitops() {
  local relay_ver="${RELAY_VERSION}"
  local relay_tag="${RELAY_IMAGE_TAG:-v${relay_ver}-g${SHORT_SHA}}"
  local expected_ver="${relay_ver}"
  if [[ "${relay_tag}" =~ ^v([0-9]+\.[0-9]+\.[0-9]+) ]]; then
    expected_ver="${BASH_REMATCH[1]}"
  fi
  local platforms="${DOCKER_PLATFORMS:-}"
  local wt_dir="" root_dir="."

  if [[ -n "${platforms}" ]]; then
    verify_remote_image_manifest "${RELAY_IMAGE_NAME}" "${relay_tag}" "${platforms}"
  fi

  if [[ "${COMMIT_AND_PUSH:-true}" == "true" ]] && git fetch origin "${GITOPS_BRANCH}" >/dev/null 2>&1; then
    wt_dir=$(mktemp -d "${TMPDIR:-/tmp}/mica-relay-gitops-XXXXXX")
    trap '[[ -n "${wt_dir:-}" ]] && { git worktree remove --force "${wt_dir}" >/dev/null 2>&1 || rm -rf "${wt_dir}"; }; trap - RETURN' RETURN
    git worktree add --detach "${wt_dir}" FETCH_HEAD >/dev/null 2>&1
    rm -rf "${wt_dir}/k8s/relay"
    mkdir -p "${wt_dir}/k8s"
    cp -R k8s/relay "${wt_dir}/k8s/"
    root_dir="${wt_dir}"
  fi

  update_relay_kustomize_fields "${root_dir}/k8s/relay/kustomization.yaml" "${relay_tag}"
  command -v kubectl >/dev/null 2>&1 && kubectl kustomize "${root_dir}/k8s/relay" >/dev/null

  if [[ -n "${wt_dir}" ]]; then
    git -C "${wt_dir}" add -A
    git -C "${wt_dir}" diff --cached --quiet || {
      git -C "${wt_dir}" \
        -c user.name="${GIT_AUTHOR_NAME:-github-actions[bot]}" \
        -c user.email="${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}" \
        commit -m "chore(gitops): deploy ${RELAY_IMAGE_NAME}:${relay_tag} to ${INFRA_NAMESPACE}" >/dev/null
      git -C "${wt_dir}" push origin "HEAD:refs/heads/${GITOPS_BRANCH}"
    }
  fi

  if is_k8s_cluster_reachable; then
    kubectl apply -f k8s/argocd-app.yaml >/dev/null 2>&1 || true
    kubectl annotate application "${ARGOCD_RELAY_APP_NAME}" -n argocd argocd.argoproj.io/refresh=hard --overwrite >/dev/null 2>&1 || true
    kubectl apply -k "${root_dir}/k8s/relay"
    kubectl rollout status deployment/github-dispatch-relay -n "${INFRA_NAMESPACE}" --timeout=120s
    kubectl exec -n "${INFRA_NAMESPACE}" deploy/github-dispatch-relay -- \
      python3 -c 'import json, urllib.request; h=json.loads(urllib.request.urlopen("http://127.0.0.1:9095/health", timeout=3).read()); m=urllib.request.urlopen("http://127.0.0.1:9095/metrics", timeout=3).read().decode(); assert h.get("status")=="ok" and "_github_workflow_status" in m; print("RELAY_LIVE_OK", h)'
  elif curl -fsS --max-time 2 "http://github-dispatch-relay.${INFRA_NAMESPACE}.svc.cluster.local:9095/health" >/dev/null 2>&1; then
    echo "[pipeline:relay-gitops] Waiting for ArgoCD to reconcile ${ARGOCD_RELAY_APP_NAME} (target version=${expected_ver})..."
    python3 - "${INFRA_NAMESPACE}" "${expected_ver}" <<'PY'
import json, sys, time, urllib.request

ns, expected_ver = sys.argv[1], sys.argv[2]
base = f"http://github-dispatch-relay.{ns}.svc.cluster.local:9095"
for _ in range(45):
    try:
        health = json.loads(urllib.request.urlopen(f"{base}/health", timeout=3).read())
        metrics = urllib.request.urlopen(f"{base}/metrics", timeout=3).read().decode()
        if health.get("status") == "ok" and health.get("version") == expected_ver and "_github_workflow_status" in metrics:
            print(f"[pipeline:relay-gitops] RELAY_LIVE_OK version={expected_ver}")
            sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
print("[pipeline:relay-gitops] ERROR: Timed out waiting for relay rollout in cluster", file=sys.stderr)
sys.exit(1)
PY
  else
    echo "[pipeline:relay-gitops] Synced k8s/relay (${RELAY_IMAGE_NAME}:${relay_tag}) to '${GITOPS_BRANCH}'."
  fi
}

# ==============================================================================
# 5. CLI Mode Dispatcher
# ==============================================================================
case "${ACTION}" in
  ingest-clean)       run_ingest_clean ;;
  select-runner)      run_select_runner ;;
  train)              run_train ;;
  ensure-artifacts)   run_ensure_artifacts ;;
  docker-build-push)  run_docker_build_push ;;
  deploy-testing)     run_deploy_testing ;;
  validate-testing)   run_validate_testing ;;
  promote-production) run_promote_production ;;
  verify-manifest)    verify_remote_image_manifest "${2:-${IMAGE_NAME}}" "${3:-${IMAGE_TAG}}" "${4:-${DOCKER_PLATFORMS:-}}" ;;
  relay-build-push)   run_relay_build_push ;;
  relay-deploy-gitops) run_relay_deploy_gitops ;;
  drift-check)        run_drift_check ;;
  *)
    echo "Usage: bash scripts/pipeline.sh {ingest-clean|select-runner|train|ensure-artifacts|docker-build-push|deploy-testing|validate-testing|promote-production|verify-manifest|relay-build-push|relay-deploy-gitops|drift-check}"
    exit 1
    ;;
esac
