#!/usr/bin/env bash
# Module:      DATA_IT901 - Big Data Architecture (2026/27)
# Assessment:  Final MLOps Pipeline
# Author:      Eamon Foy (L00204886)
# ==============================================================================
# Portable Environment & Manifest Configurator (scripts/configure_env.sh)
# ==============================================================================
# Purpose & Context:
#   Keeps `.env` as the single source of truth across local dev, Kubernetes/KinD,
#   Kustomize overlays (`testing`, `production`, `infra`, `relay`), ArgoCD, and GitHub Actions.
# Inputs:
#   CLI action (`init|check|configure|github-secrets|github-rules|github-rules-off`),
#   `.env.example`, `.env`, and Kubernetes/Grafana/Prometheus templates.
# Outputs:
#   Synchronized YAML manifests, `.env`, and GitHub repository variables/secrets/rulesets.
# Dependencies:
#   bash, python3 (with PyYAML), sed, optional `kubectl` and `gh`.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"

ACTION="${1:-check}"

# Purpose: Cross-platform (macOS + Linux) in-place `sed -E` wrapper cleaning up `.bak` files.
# Args:    $1 - Target file path; $@ - One or more `-E` sed expressions.
sed_inplace() {
  local file="$1"
  shift
  [[ -f "${file}" ]] || return 0
  local expr
  for expr in "$@"; do
    sed -i.bak -E "${expr}" "${file}"
  done
  rm -f "${file}.bak"
}

# ==============================================================================
# 1. Initialize & Inspect `.env`
# ==============================================================================
# Purpose: Creates `.env` from `.env.example` or backfills missing keys into existing `.env`.
# Side Effects: Appends only missing variables while preserving existing user customizations.
init_env() {
  if [[ ! -f ".env" ]]; then
    cp ".env.example" ".env"
    echo "[configure_env] Created .env from .env.example."
    return 0
  fi

  local key line appended=0
  while IFS= read -r line || [[ -n "${line}" ]]; do
    if [[ "${line}" =~ ^([A-Z0-9_]+)= ]]; then
      key="${BASH_REMATCH[1]}"
      if ! grep -qE "^[[:space:]]*${key}=" ".env"; then
        [[ "${appended}" -eq 0 ]] && printf "\n# Auto-synced new defaults from .env.example\n" >> ".env"
        printf "%s\n" "${line}" >> ".env"
        appended=$((appended + 1))
      fi
    fi
  done < ".env.example"

  if [[ "${appended}" -gt 0 ]]; then
    echo "[configure_env] Added ${appended} new setting(s) from .env.example into .env."
  else
    echo "[configure_env] .env is up to date."
  fi
}

# Purpose: Displays resolved configuration summary with secrets (`DOCKERHUB_TOKEN`, password) redacted.
check_env() {
  load_project_env
  local token_status="NOT SET (local-only image builds)"
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    token_status="SET (****${DOCKERHUB_TOKEN: -4})"
  fi

  cat <<EOF
==============================================================================
  ACTIVE MLOPS ENVIRONMENT CONFIGURATION (.env)
==============================================================================
  [GitHub & GitOps]
    GITHUB_REPO            = ${GITHUB_REPO} (code: ${GIT_BRANCH} | gitops: ${GITOPS_BRANCH})
    ARGOCD_APPS            = ${ARGOCD_TEST_APP_NAME}, ${ARGOCD_APP_NAME}

  [Docker Hub & Unified SemVer Image]
    DOCKERHUB_USERNAME     = ${DOCKERHUB_USERNAME}
    DOCKERHUB_TOKEN        = ${token_status}
    IMAGE_NAME             = ${IMAGE_NAME} (tag: ${IMAGE_TAG})

  [KinD Cluster, Namespaces & HTTPS (:443) Ingress]
    CLUSTER_NAME           = ${CLUSTER_NAME} (infra: ${INFRA_NAMESPACE})
    TESTING_NAMESPACE      = ${TESTING_NAMESPACE} (https://${APP_TEST_HOST})
    PRODUCTION_NAMESPACE   = ${PRODUCTION_NAMESPACE} (https://${APP_HOST})
    MLFLOW_URL             = https://${MLFLOW_HOST}
    ARGOCD_URL             = https://${ARGOCD_HOST}
    GRAFANA_URL            = https://${GRAFANA_HOST} (user: ${GRAFANA_ADMIN_USER} | pass: ****)
    PROMETHEUS_URL         = https://${PROMETHEUS_HOST}

  [MLOps Thresholds & Observability Cadence]
    DATA_ROWS / SEED       = ${DATA_ROWS} / ${RANDOM_SEED}
    MIN_R2 / DRIFT_GATE    = ${MIN_R2} / ${DRIFT_THRESHOLD} (SLO <= ${LATENCY_SLO_SECONDS}s)
    DRIFT_WINDOW / MIN / D = ${DRIFT_WINDOW_SIZE} / ${DRIFT_MIN_SAMPLES} / ${DRIFT_LOOKBACK_DAYS}d
    SCRAPE / UI REFRESH    = ${PROMETHEUS_SCRAPE_INTERVAL} / ${GRAFANA_REFRESH_INTERVAL}
    ALERT EVAL / FOR / RPT = ${ALERT_EVAL_INTERVAL} / ${ALERT_FOR_DURATION} / ${ALERT_REPEAT_INTERVAL} (cooldown: ${RELAY_COOLDOWN_SECONDS}s)
==============================================================================
EOF
}

# ==============================================================================
# 2. Propagate `.env` Values into Kubernetes, Kustomize & KinD Manifests
# ==============================================================================
# Purpose: Safely parses and re-renders embedded YAML/JSON ConfigMap documents inside
#          `k8s/infra/monitoring.yaml` (`prometheus.yml`, `datasource.yml`, `alerting.yml`,
#          `donegal-mica-mlops.json`) plus relay env vars inside `k8s/relay/`.
# Notes:   Round-tripping via PyYAML/json preserves surrounding comments while updating thresholds.
sync_monitoring_manifest() {
  local py
  py=$(resolve_python)
  "${py}" - <<'PYEOF'
import json
import os
from pathlib import Path
import re
import yaml

path = Path("k8s/infra/monitoring.yaml")
text = path.read_text(encoding="utf-8")

infra_ns = os.environ["INFRA_NAMESPACE"]
prod_ns = os.environ["PRODUCTION_NAMESPACE"]
test_ns = os.environ["TESTING_NAMESPACE"]
app_name = os.environ["APP_NAME"]
grafana_host = os.environ["GRAFANA_HOST"]
prom_host = os.environ["PROMETHEUS_HOST"]
tls_secret = os.environ["TLS_SECRET_NAME"]
app_host = os.environ["APP_HOST"]
app_test_host = os.environ["APP_TEST_HOST"]
mlflow_host = os.environ["MLFLOW_HOST"]
argocd_host = os.environ["ARGOCD_HOST"]
github_repo = os.environ["GITHUB_REPO"]
git_branch = os.environ["GIT_BRANCH"]
scrape_iv = os.environ["PROMETHEUS_SCRAPE_INTERVAL"]
refresh_iv = os.environ["GRAFANA_REFRESH_INTERVAL"]
drift_thr = float(os.environ["DRIFT_THRESHOLD"])
drift_pct = int(round(drift_thr * 100))
drift_win = int(os.environ["DRIFT_WINDOW_SIZE"])
drift_min = int(os.environ["DRIFT_MIN_SAMPLES"])
alert_eval = os.environ["ALERT_EVAL_INTERVAL"]
alert_for = os.environ["ALERT_FOR_DURATION"]
alert_repeat = os.environ["ALERT_REPEAT_INTERVAL"]
cooldown_s = os.environ["RELAY_COOLDOWN_SECONDS"]
gh_cache_s = os.environ["GITHUB_STATUS_CACHE_SECONDS"]
slo_sec = float(os.environ["LATENCY_SLO_SECONDS"])
slo_ms = round(slo_sec * 1000, 2)
slo_ms_str = str(int(slo_ms)) if slo_ms == int(slo_ms) else str(slo_ms)

# 1. Update outer K8s metadata namespaces and Ingress hosts/TLS secrets
text = re.sub(r"(^\s*namespace:\s*)[a-z0-9-]+", rf"\g<1>{infra_ns}", text, flags=re.MULTILINE)

text = re.sub(r"(secretName:\s*)[a-z0-9.-]+", rf"\g<1>{tls_secret}", text)
text = re.sub(
    r"(name: prometheus-ingress[\s\S]*?- hosts:\n\s*- )[^\n]+(\n[\s\S]*?- host: )[^\n]+",
    rf"\g<1>{prom_host}\g<2>{prom_host}",
    text,
)
text = re.sub(
    r"(name: grafana-ingress[\s\S]*?- hosts:\n\s*- )[^\n]+(\n[\s\S]*?- host: )[^\n]+",
    rf"\g<1>{grafana_host}\g<2>{grafana_host}",
    text,
)

# 2. Update embedded prometheus.yml, datasource.yml, alerting.yml, and donegal-mica-mlops.json
docs = list(yaml.safe_load_all(text))
prom_cm = next(d for d in docs if d.get("metadata", {}).get("name") == "prometheus-config")["data"]
prom_cfg = yaml.safe_load(prom_cm["prometheus.yml"])
prom_cfg["global"]["scrape_interval"] = scrape_iv
prom_cfg["global"]["evaluation_interval"] = scrape_iv
for job in prom_cfg["scrape_configs"]:
    if job["job_name"] == "donegal-mica-pods":
        job["kubernetes_sd_configs"][0]["namespaces"]["names"] = [prod_ns, test_ns]
        for rel in job["relabel_configs"]:
            if rel.get("source_labels") == ["__meta_kubernetes_pod_label_app"]:
                rel["regex"] = app_name
    elif job["job_name"] == "grafana-auto-heal-relay":
        job["static_configs"][0]["targets"] = [f"github-dispatch-relay.{infra_ns}.svc.cluster.local:9095"]

graf_cm = next(d for d in docs if d.get("metadata", {}).get("name") == "grafana-provisioning")["data"]
ds_cfg = yaml.safe_load(graf_cm["datasource.yml"])
ds_cfg["datasources"][0]["url"] = f"http://prometheus.{infra_ns}.svc.cluster.local:9090"
ds_cfg["datasources"][0]["jsonData"]["timeInterval"] = scrape_iv

alert_cfg = yaml.safe_load(graf_cm["alerting.yml"])
alert_cfg["contactPoints"][0]["receivers"][0]["settings"]["url"] = (
    f"http://github-dispatch-relay.{infra_ns}.svc.cluster.local:9095/webhook"
)
alert_cfg["policies"][0]["repeat_interval"] = alert_repeat
alert_cfg["groups"][0]["interval"] = alert_eval
rule = alert_cfg["groups"][0]["rules"][0]
rule["for"] = alert_for
rule["labels"]["environment"] = prod_ns
rule["annotations"]["summary"] = (
    f"Production Donegal Mica feature drift >= {drift_pct}% — dispatching Stage 2 retraining"
)
rule["data"][0]["model"]["expr"] = (
    f'max(mica_drift_share{{environment="{prod_ns}"}} and on(pod) (up{{job="donegal-mica-pods"}} == 1)) or vector(0)'
)
rule["data"][2]["model"]["conditions"][0]["evaluator"]["params"] = [round(max(drift_thr - 0.001, 0.0), 4)]

db = json.loads(graf_cm["donegal-mica-mlops.json"])
db["refresh"] = refresh_iv
db["links"] = [
    {"icon": "bolt", "targetBlank": True, "title": "Predictor UI (Prod)", "type": "link", "url": f"https://{app_host}"},
    {"icon": "shield", "targetBlank": True, "title": "Predictor UI (Testing)", "type": "link", "url": f"https://{app_test_host}"},
    {"icon": "database", "targetBlank": True, "title": "MLflow Registry", "type": "link", "url": f"https://{mlflow_host}"},
    {"icon": "cloud-upload", "targetBlank": True, "title": "ArgoCD GitOps", "type": "link", "url": f"https://{argocd_host}"},
    {"icon": "external link", "targetBlank": True, "title": "GitHub Actions", "type": "link", "url": f"https://github.com/{github_repo}/actions"},
]
env_var = db["templating"]["list"][0]
env_var["current"] = {"selected": True, "text": prod_ns, "value": prod_ns}
env_var["options"] = [
    {"selected": True, "text": prod_ns, "value": prod_ns},
    {"selected": False, "text": test_ns, "value": test_ns},
]
env_var["query"] = f"{prod_ns},{test_ns}"

by_id = {p["id"]: p for p in db["panels"]}
by_id[1]["title"] = f"Dataset Drift Share (>={drift_pct}% Gate)"
by_id[1]["fieldConfig"]["defaults"]["thresholds"]["steps"] = [
    {"color": "green", "value": None},
    {"color": "orange", "value": round(drift_thr * 0.5, 4)},
    {"color": "red", "value": drift_thr},
]
by_id[3]["title"] = f"Drift Sample Gate ({drift_min} Min / {drift_win} Max)"
by_id[3]["fieldConfig"]["defaults"]["max"] = drift_win
by_id[3]["fieldConfig"]["defaults"]["thresholds"]["steps"] = [
    {"color": "blue", "value": None},
    {"color": "green", "value": drift_min},
]
by_id[10]["targets"][0]["expr"] = (
    f'max by (registry_semver) (mica_build_info{{environment="{prod_ns}"}} and on(pod) (up{{job="donegal-mica-pods"}} == 1))'
)
by_id[10]["targets"][1]["expr"] = (
    f'max by (registry_semver) (mica_build_info{{environment="{test_ns}"}} and on(pod) (up{{job="donegal-mica-pods"}} == 1))'
)
cd_min = max(1, int(round(float(cooldown_s) / 60.0)))
by_id[12]["targets"][1]["legendFormat"] = f"{cd_min}m Cooldown Lock"
by_id[300]["title"] = f"3. ONNX Inference Latency SLOs (<= {slo_ms_str}ms), Risk Tiers & Replica Split ($environment)"
by_id[14]["title"] = f"ONNX Inference Latency (P50 / P95 / P99 vs. {slo_ms_str}ms SLO) & Canary Heartbeat"
by_id[14]["fieldConfig"]["defaults"]["thresholds"]["steps"] = [
    {"color": "green", "value": None},
    {"color": "red", "value": slo_sec},
]

def _indent_block(raw_str: str) -> str:
    return "\n".join("    " + ln if ln else "" for ln in raw_str.rstrip("\n").splitlines()) + "\n"

for key_name, content_str in (
    ("prometheus.yml", yaml.safe_dump(prom_cfg, sort_keys=False)),
    ("datasource.yml", yaml.safe_dump(ds_cfg, sort_keys=False)),
    ("alerting.yml", yaml.safe_dump(alert_cfg, sort_keys=False)),
    ("donegal-mica-mlops.json", json.dumps(db, indent=2)),
):
    pat = re.compile(rf"(  {re.escape(key_name)}: \|\n)(?:    .*\n|\n)+?(?=(?:  [a-zA-Z0-9_.-]+: \||---))", re.MULTILINE)
    text, n = pat.subn(lambda m, c=_indent_block(content_str): m.group(1) + c, text, count=1)
    assert n == 1, f"Failed updating {key_name} (matches={n})"

path.write_text(text, encoding="utf-8")

# 3. Sync `.env` namespace, image repo, and relay settings into standalone `k8s/relay/`
relay_image_name = os.environ["RELAY_IMAGE_NAME"]
relay_deploy_path = Path("k8s/relay/deployment.yaml")
relay_text = relay_deploy_path.read_text(encoding="utf-8")
relay_text = re.sub(r"(^\s*namespace:\s*)[a-z0-9-]+", rf"\g<1>{infra_ns}", relay_text, flags=re.MULTILINE)
relay_text = re.sub(r"(^\s*image:\s*)[^\n:]+(:[^\n]+)?", rf"\g<1>{relay_image_name}\g<2>", relay_text, flags=re.MULTILINE)
for env_key, env_val in (
    ("GITHUB_REPO", github_repo),
    ("GIT_BRANCH", git_branch),
    ("PRODUCTION_NAMESPACE", prod_ns),
    ("RELAY_COOLDOWN_SECONDS", cooldown_s),
    ("GITHUB_STATUS_CACHE_SECONDS", gh_cache_s),
):
    relay_text = re.sub(
        rf"(- name: {env_key}\n\s*value: )\"[^\"]*\"",
        lambda m, v=env_val: f'{m.group(1)}"{v}"',
        relay_text,
    )
relay_deploy_path.write_text(relay_text, encoding="utf-8")

relay_kustom_path = Path("k8s/relay/kustomization.yaml")
relay_kustom = relay_kustom_path.read_text(encoding="utf-8")
relay_kustom = re.sub(r"(^namespace:\s*)[a-z0-9-]+", rf"\g<1>{infra_ns}", relay_kustom, flags=re.MULTILINE)
relay_kustom = re.sub(r"(^\s*-?\s*name:\s*)\S+", rf"\g<1>{relay_image_name}", relay_kustom, flags=re.MULTILINE)
relay_kustom = re.sub(r"(^\s*newName:\s*)\S+", rf"\g<1>{relay_image_name}", relay_kustom, flags=re.MULTILINE)
relay_kustom_path.write_text(relay_kustom, encoding="utf-8")
PYEOF
}

# Purpose: Propagates `.env` settings into KinD, ArgoCD, base, overlay, infra, and relay YAMLs,
#          then runs `kubectl kustomize` dry-runs to catch syntax errors before commit/apply.
# Failures: Exits non-zero if any Kustomize build fails.
sync_manifests() {
  load_project_env
  echo "[configure_env] Synchronizing Kubernetes, Kustomize & KinD manifests from .env..."

  sed_inplace "kind-config.yaml" "s|^name: .*|name: ${CLUSTER_NAME}|g"
  sed_inplace "k8s/argocd-app.yaml" \
    "s|repoURL: .*|repoURL: https://github.com/${GITHUB_REPO}.git|g" \
    "s|targetRevision: .*|targetRevision: ${GITOPS_BRANCH}|g"
  sed_inplace "k8s/base/deployment.yaml" \
    "/name: DRIFT_WINDOW_SIZE/{n;s|value: .*|value: \"${DRIFT_WINDOW_SIZE}\"|;}" \
    "/name: DRIFT_MIN_SAMPLES/{n;s|value: .*|value: \"${DRIFT_MIN_SAMPLES}\"|;}" \
    "/name: DRIFT_LOOKBACK_DAYS/{n;s|value: .*|value: \"${DRIFT_LOOKBACK_DAYS}\"|;}" \
    "/name: MLFLOW_TRACKING_URI/{n;s|value: .*|value: \"http://mlflow-tracking.${INFRA_NAMESPACE}.svc.cluster.local:5000\"|;}"
  sed_inplace "k8s/infra/github-runner.yaml" \
    "s|^([[:space:]]*namespace:[[:space:]]*).*|\1${INFRA_NAMESPACE}|g" \
    "/name: REPO_URL/{n;s|value: .*|value: \"https://github.com/${GITHUB_REPO}\"|;}" \
    "/name: RUNNER_NAME/{n;s|value: .*|value: \"${RUNNER_NAME}\"|;}" \
    "/name: LABELS/{n;s|value: .*|value: \"${RUNNER_LABELS}\"|;}" \
    "/name: MLFLOW_TRACKING_URI/{n;s|value: .*|value: \"http://mlflow-tracking.${INFRA_NAMESPACE}.svc.cluster.local:5000\"|;}"

  # Keep image repository name synchronized across base and both Kustomize overlays.
  local kfile
  for kfile in k8s/base/kustomization.yaml k8s/overlays/testing/kustomization.yaml k8s/overlays/production/kustomization.yaml; do
    sed_inplace "${kfile}" "s|newName: .*|newName: ${IMAGE_NAME}|g"
  done

  # Sync Ingress hostnames, TLS secrets, and overlay namespaces.
  sed_inplace "k8s/base/ingress.yaml" \
    "s|secretName: .*|secretName: ${TLS_SECRET_NAME}|g" \
    "s|- [a-zA-Z0-9.-]*localtest\.me|- ${APP_HOST}|g" \
    "s|host: .*|host: ${APP_HOST}|g"
  sed_inplace "k8s/overlays/testing/kustomization.yaml" \
    "s|^namespace: .*|namespace: ${TESTING_NAMESPACE}|g" \
    "s|- host: .*|- host: ${APP_TEST_HOST}|g"
  sed_inplace "k8s/overlays/production/kustomization.yaml" \
    "s|^namespace: .*|namespace: ${PRODUCTION_NAMESPACE}|g"
  sed_inplace "k8s/infra/mlflow.yaml" \
    "s|^([[:space:]]*namespace:[[:space:]]*).*|\1${INFRA_NAMESPACE}|g" \
    "s|secretName: .*|secretName: ${TLS_SECRET_NAME}|g" \
    "s|- host: .*|- host: ${MLFLOW_HOST}|g"
  sed_inplace "k8s/infra/argocd-ingress.yaml" \
    "s|secretName: .*|secretName: ${TLS_SECRET_NAME}|g" \
    "s|- host: .*|- host: ${ARGOCD_HOST}|g"

  sync_monitoring_manifest

  # Dry-run Kustomize rendering to catch any YAML syntax issues immediately.
  if command -v kubectl >/dev/null 2>&1; then
    kubectl kustomize k8s/overlays/testing >/dev/null
    kubectl kustomize k8s/overlays/production >/dev/null
    kubectl kustomize k8s/infra >/dev/null
    kubectl kustomize k8s/relay >/dev/null
    echo "[configure_env] Verified Kustomize overlays (testing, production, infra & relay) render cleanly."
  fi
}

# ==============================================================================
# 3. Push Variables & Secrets to GitHub Actions (`gh` CLI)
# ==============================================================================
# Purpose: Pushes 13 `.env` variables and `DOCKERHUB_*`/`GH_PAT` secrets to GitHub Actions via `gh`.
# Failures: Exits 1 when `gh` CLI is unavailable.
sync_github_secrets() {
  load_project_env
  if ! command -v gh >/dev/null 2>&1; then
    echo "[configure_env] ERROR: GitHub CLI (gh) is not installed." >&2
    exit 1
  fi

  echo "[configure_env] Syncing variables and secrets to GitHub repository ${GITHUB_REPO}..."
  local var_name
  for var_name in GITOPS_BRANCH IMAGE_NAME RELAY_IMAGE_NAME CLUSTER_NAME TESTING_NAMESPACE PRODUCTION_NAMESPACE MIN_R2 DRIFT_THRESHOLD DRIFT_WINDOW_SIZE DRIFT_MIN_SAMPLES DRIFT_LOOKBACK_DAYS MLFLOW_EXPERIMENT_NAME MLFLOW_MODEL_NAME; do
    gh variable set "${var_name}" --body "${!var_name}" --repo "${GITHUB_REPO}"
  done

  if [[ -n "${DOCKERHUB_USERNAME:-}" ]]; then
    gh secret set DOCKERHUB_USERNAME --body "${DOCKERHUB_USERNAME}" --repo "${GITHUB_REPO}"
  fi
  if [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
    gh secret set DOCKERHUB_TOKEN --body "${DOCKERHUB_TOKEN}" --repo "${GITHUB_REPO}"
    echo "[configure_env] Synced DOCKERHUB_USERNAME, DOCKERHUB_TOKEN, and 12 variables to ${GITHUB_REPO}."
  else
    echo "[configure_env] Note: DOCKERHUB_TOKEN is empty in .env; skipped secret update."
  fi

  # Sync `GH_PAT` so GitHub Actions `select-runner` can query self-hosted KinD runner status without HTTP 403.
  local gh_pat="${GITHUB_PAT:-${GH_PAT:-}}"
  [[ -z "${gh_pat}" ]] && gh_pat=$(gh auth token 2>/dev/null || echo "")
  if [[ -n "${gh_pat}" ]]; then
    gh secret set GH_PAT --body "${gh_pat}" --repo "${GITHUB_REPO}"
    echo "[configure_env] Synced GH_PAT secret for self-hosted KinD runner auto-detection."
  fi
}

# ==============================================================================
# 4. Apply GitHub Repository Rulesets (`main` PR-gated + `gitops` automated)
# ==============================================================================
# Purpose: Idempotently configures branch protection rulesets on `main` (PR + WF1 check)
#          and `gitops` (deletion + non-fast-forward blocked while allowing automated CI tag pushes).
# Args:    $1 - Enforcement mode ("active" or "disabled", default "active").
sync_github_rules() {
  local enforcement="${1:-active}"
  load_project_env
  if ! command -v gh >/dev/null 2>&1; then
    echo "[configure_env] ERROR: GitHub CLI (gh) is not installed." >&2
    exit 1
  fi

  # Ensure `origin/${GITOPS_BRANCH}` exists before attaching its protection ruleset.
  if ! git ls-remote --exit-code --heads origin "${GITOPS_BRANCH}" >/dev/null 2>&1; then
    echo "[configure_env] Creating remote '${GITOPS_BRANCH}' branch from HEAD..."
    git push origin "HEAD:refs/heads/${GITOPS_BRANCH}"
  fi

  local existing_json main_id gitops_id
  existing_json=$(gh api "repos/${GITHUB_REPO}/rulesets" 2>/dev/null || echo "[]")
  main_id=$(python3 -c 'import json,sys; print(next((str(r["id"]) for r in json.loads(sys.argv[1]) if r.get("name")=="donegal-mica-main-protection"), ""))' "${existing_json}")
  gitops_id=$(python3 -c 'import json,sys; print(next((str(r["id"]) for r in json.loads(sys.argv[1]) if r.get("name")=="donegal-mica-gitops-protection"), ""))' "${existing_json}")

  local main_method="POST" main_endpoint="repos/${GITHUB_REPO}/rulesets"
  [[ -n "${main_id}" ]] && { main_method="PUT"; main_endpoint="repos/${GITHUB_REPO}/rulesets/${main_id}"; }
  gh api -X "${main_method}" "${main_endpoint}" --input - >/dev/null <<EOF
{
  "name": "donegal-mica-main-protection",
  "target": "branch",
  "enforcement": "${enforcement}",
  "conditions": { "ref_name": { "include": ["refs/heads/${GIT_BRANCH}"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": false,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": false
      }
    },
    {
      "type": "required_status_checks",
      "parameters": {
        "strict_required_status_checks_policy": false,
        "required_status_checks": [
          { "context": "Generate, Clean, Validate & Test via Makefile" }
        ]
      }
    }
  ]
}
EOF

  local gitops_method="POST" gitops_endpoint="repos/${GITHUB_REPO}/rulesets"
  [[ -n "${gitops_id}" ]] && { gitops_method="PUT"; gitops_endpoint="repos/${GITHUB_REPO}/rulesets/${gitops_id}"; }
  gh api -X "${gitops_method}" "${gitops_endpoint}" --input - >/dev/null <<EOF
{
  "name": "donegal-mica-gitops-protection",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["refs/heads/${GITOPS_BRANCH}"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" }
  ]
}
EOF

  echo "[configure_env] Updated GitHub Ruleset on ${GITHUB_REPO}: '${GIT_BRANCH}' enforcement='${enforcement}' ('${GITOPS_BRANCH}' force-push/delete blocked)."
}

# ==============================================================================
# 5. CLI Mode Dispatcher
# ==============================================================================
case "${ACTION}" in
  init)                   init_env; check_env ;;
  check|status)           check_env ;;
  sync|configure)         init_env; sync_manifests; check_env ;;
  github-secrets|secrets) sync_github_secrets ;;
  github-rules|rules)     sync_github_rules "${2:-active}" ;;
  github-rules-off)       sync_github_rules "disabled" ;;
  *)
    echo "Usage: bash scripts/configure_env.sh {init|check|configure|github-secrets|github-rules|github-rules-off}"
    exit 1
    ;;
esac
