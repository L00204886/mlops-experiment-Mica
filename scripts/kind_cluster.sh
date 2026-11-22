#!/usr/bin/env bash
# ==============================================================================
# 3-Node KinD Cluster, Trusted TLS (:443) & In-Cluster Runner Manager
# (scripts/kind_cluster.sh)
# ==============================================================================
# Subcommands: {up|recreate|start|stop|delete|tls|register-runner}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."
# shellcheck source=scripts/common.sh
source "${SCRIPT_DIR}/common.sh"
load_project_env

ACTION="${1:-up}"
INGRESS_NGINX_MANIFEST="https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml"

get_cluster_nodes() {
  kind get nodes --name "${CLUSTER_NAME}" 2>/dev/null || true
}

setup_tls_certificates() {
  echo "[kind_cluster:tls] Setting up trusted TLS certificates for https://*.localtest.me (port 443)..."
  mkdir -p certs
  local cert_file="certs/localtest.crt"
  local key_file="certs/localtest.key"
  local ca_file="certs/rootCA.pem"

  if ! command -v mkcert >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
    HOMEBREW_NO_AUTO_UPDATE=1 brew install mkcert >/dev/null 2>&1 || true
  fi

  if [[ ! -f "${cert_file}" ]] || [[ ! -f "${key_file}" ]]; then
    if command -v mkcert >/dev/null 2>&1; then
      CAROOT="${PWD}/certs" mkcert \
        -cert-file "${cert_file}" \
        -key-file "${key_file}" \
        "*.localtest.me" \
        "localtest.me" \
        "${APP_TEST_HOST}" \
        "${APP_HOST}" \
        "${ARGOCD_HOST}" \
        "${MLFLOW_HOST}" \
        "${GRAFANA_HOST}" \
        "${PROMETHEUS_HOST}" \
        "localhost" \
        "127.0.0.1" >/dev/null 2>&1
    else
      openssl genrsa -out certs/rootCA-key.pem 2048 >/dev/null 2>&1
      openssl req -x509 -new -nodes -key certs/rootCA-key.pem -sha256 -days 3650 \
        -out "${ca_file}" \
        -subj "/C=IE/ST=Donegal/L=Letterkenny/O=ATU Donegal Mica MLOps/CN=Donegal Mica Localtest Root CA" >/dev/null 2>&1
      cat > certs/openssl-san.cnf <<EOF
[req]
default_bits = 2048
prompt = no
default_md = sha256
req_extensions = req_ext
distinguished_name = dn
[dn]
CN = *.localtest.me
[req_ext]
subjectAltName = @alt_names
[alt_names]
DNS.1 = *.localtest.me
DNS.2 = localtest.me
DNS.3 = ${APP_TEST_HOST}
DNS.4 = ${APP_HOST}
DNS.5 = ${ARGOCD_HOST}
DNS.6 = ${MLFLOW_HOST}
DNS.7 = ${GRAFANA_HOST}
DNS.8 = ${PROMETHEUS_HOST}
DNS.9 = localhost
IP.1 = 127.0.0.1
EOF
      openssl genrsa -out "${key_file}" 2048 >/dev/null 2>&1
      openssl req -new -key "${key_file}" -out certs/localtest.csr -config certs/openssl-san.cnf >/dev/null 2>&1
      openssl x509 -req -in certs/localtest.csr -CA "${ca_file}" -CAkey certs/rootCA-key.pem \
        -CAcreateserial -out "${cert_file}" -days 825 -sha256 \
        -extensions req_ext -extfile certs/openssl-san.cnf >/dev/null 2>&1
    fi

    if [[ -f "${ca_file}" ]] && command -v security >/dev/null 2>&1; then
      security add-trusted-cert -r trustRoot -k "${HOME}/Library/Keychains/login.keychain-db" "${ca_file}" >/dev/null 2>&1 || true
    fi
  fi

  if [[ -f "${ca_file}" ]]; then
    export SSL_CERT_FILE="${PWD}/${ca_file}"
    export REQUESTS_CA_BUNDLE="${PWD}/${ca_file}"
    export CURL_CA_BUNDLE="${PWD}/${ca_file}"
  fi

  if is_k8s_cluster_reachable; then
    for ns in ingress-nginx mlops-infra argocd "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}"; do
      kubectl create namespace "${ns}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
      kubectl create secret tls "${TLS_SECRET_NAME}" \
        --cert="${cert_file}" \
        --key="${key_file}" \
        -n "${ns}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    done
    echo "[kind_cluster:tls] Synced TLS secret '${TLS_SECRET_NAME}' across all namespaces."
  fi
}

configure_argocd_repo_secret() {
  local gh_pat="${GITHUB_TOKEN:-}"
  if [[ -z "${gh_pat}" ]] && command -v gh >/dev/null 2>&1; then
    gh_pat=$(gh auth token 2>/dev/null || echo "")
  fi

  if [[ -n "${gh_pat}" ]]; then
    cat <<EOF | kubectl apply -f - >/dev/null
apiVersion: v1
kind: Secret
metadata:
  name: github-repo-creds
  namespace: argocd
  labels:
    argocd.argoproj.io/secret-type: repository
stringData:
  type: git
  url: https://github.com/${GITHUB_REPO}.git
  username: ${GITHUB_USER}
  password: ${gh_pat}
EOF
    for ns in "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}"; do
      kubectl create secret generic github-ops-secret \
        -n "${ns}" \
        --from-literal=GITHUB_PAT="${gh_pat}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    done
  fi
}

register_in_cluster_runner() {
  kubectl create namespace mlops-infra --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  if command -v gh >/dev/null 2>&1; then
    local reg_token
    reg_token=$(gh api -X POST "repos/${GITHUB_REPO}/actions/runners/registration-token" --jq '.token' 2>/dev/null || echo "")
    if [[ -n "${reg_token}" ]]; then
      kubectl create secret generic github-runner-secret \
        -n mlops-infra \
        --from-literal=RUNNER_TOKEN="${reg_token}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
      kubectl apply -f k8s/infra/github-runner.yaml
      kubectl rollout restart deployment/github-actions-runner -n mlops-infra >/dev/null 2>&1 || true
      echo "[kind_cluster:runner] In-cluster GitHub Actions runner deployed (labels: ${RUNNER_LABELS})."
      return 0
    fi
  fi
  echo "[kind_cluster:runner] Note: Could not mint runner token via gh CLI; workflows will fall back to ubuntu-latest."
}

up_cluster() {
  bash scripts/configure_env.sh configure >/dev/null
  bash scripts/pipeline.sh ensure-artifacts

  if ! docker image inspect "${IMAGE_NAME}:${IMAGE_TAG}" >/dev/null 2>&1; then
    docker build -f docker/Dockerfile -t "${IMAGE_NAME}:${IMAGE_TAG}" -t "${IMAGE_NAME}:latest" .
  fi

  if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    local node_count has_443
    node_count=$(get_cluster_nodes | wc -l | tr -d ' ')
    has_443=$(docker port "${CLUSTER_NAME}-control-plane" 2>/dev/null | grep -c ":443$" || true)
    if [[ "${node_count}" -lt 3 ]] || [[ "${has_443}" -eq 0 ]]; then
      echo "[kind_cluster] Recreating '${CLUSTER_NAME}' to apply 3-node + port 443 topology..."
      kind delete cluster --name "${CLUSTER_NAME}"
    fi
  fi

  if ! kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    echo "[kind_cluster] Creating 3-node KinD cluster '${CLUSTER_NAME}'..."
    kind create cluster --config kind-config.yaml
  fi

  kubectl label node "${CLUSTER_NAME}-control-plane" ingress-ready=true --overwrite >/dev/null 2>&1 || true
  for node in $(kubectl get nodes --no-headers -o custom-columns=":metadata.name" | grep "worker" || true); do
    kubectl label node "${node}" mlops.atu.ie/role=serving-worker --overwrite >/dev/null
  done

  for ns in ingress-nginx mlops-infra argocd "${TESTING_NAMESPACE}" "${PRODUCTION_NAMESPACE}"; do
    kubectl create namespace "${ns}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  done

  setup_tls_certificates

  echo "[kind_cluster] Installing/verifying NGINX Ingress Controller on control-plane..."
  kubectl apply -f "${INGRESS_NGINX_MANIFEST}" >/dev/null
  kubectl patch deployment ingress-nginx-controller -n ingress-nginx \
    --type merge \
    -p '{"spec":{"template":{"spec":{"nodeSelector":{"kubernetes.io/os":"linux","ingress-ready":"true"}}}}}' >/dev/null
  kubectl rollout status deployment/ingress-nginx-controller -n ingress-nginx --timeout=180s

  for kfile in k8s/overlays/testing/kustomization.yaml k8s/overlays/production/kustomization.yaml; do
    if [[ -f "${kfile}" ]]; then
      local ktag
      ktag=$(grep -E 'newTag:' "${kfile}" | head -n 1 | awk '{print $2}' | tr -d '"' || true)
      if [[ -n "${ktag}" ]] && [[ "${ktag}" != "${IMAGE_TAG}" ]]; then
        docker tag "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:${ktag}"
        kind load docker-image "${IMAGE_NAME}:${ktag}" --name "${CLUSTER_NAME}"
      fi
    fi
  done
  kind load docker-image "${IMAGE_NAME}:${IMAGE_TAG}" "${IMAGE_NAME}:latest" --name "${CLUSTER_NAME}"

  echo "[kind_cluster] Applying infrastructure (MLflow, Prometheus, Grafana) and testing overlay..."
  kubectl apply -k k8s/infra
  kubectl apply -k k8s/overlays/testing

  if [[ "${INSTALL_ARGOCD}" == "true" ]]; then
    echo "[kind_cluster] Configuring ArgoCD GitOps (https://${ARGOCD_HOST})..."
    kubectl apply -n argocd --server-side --force-conflicts -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml >/dev/null
    kubectl patch configmap argocd-cmd-params-cm -n argocd --type merge -p '{"data":{"server.insecure":"true"}}' >/dev/null
    kubectl rollout status deployment/argocd-server -n argocd --timeout=180s
    configure_argocd_repo_secret
    kubectl apply -f k8s/infra/argocd-ingress.yaml
    kubectl apply -f k8s/argocd-app.yaml
  fi

  if [[ "${INSTALL_RUNNER}" == "true" ]]; then
    register_in_cluster_runner
  fi

  kubectl rollout status deployment/mlflow-tracking -n mlops-infra --timeout=120s
  kubectl rollout status deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" --timeout=120s

  for _ in {1..15}; do
    curl -kfsS "https://${APP_TEST_HOST}/health/deep" >/dev/null 2>&1 && break
    sleep 2
  done

  MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" MLFLOW_TRACKING_INSECURE_TLS="true" bash scripts/pipeline.sh train || true
  MLFLOW_TRACKING_URI="https://${MLFLOW_HOST}" MLFLOW_TRACKING_INSECURE_TLS="true" bash scripts/pipeline.sh validate-testing

  echo "[kind_cluster] Promoting validated deployment to '${PRODUCTION_NAMESPACE}' (https://${APP_HOST})..."
  kubectl apply -k k8s/overlays/production
  kubectl rollout status deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" --timeout=120s

  for _ in {1..15}; do
    curl -kfsS "https://${APP_HOST}/health/deep" >/dev/null 2>&1 && break
    sleep 2
  done
  bash scripts/k8s_status.sh all
}

stop_cluster() {
  local nodes
  nodes=$(get_cluster_nodes)
  [[ -z "${nodes}" ]] && { echo "[kind_cluster] Cluster '${CLUSTER_NAME}' does not exist."; exit 0; }
  for node in $(echo "${nodes}" | grep "worker" || true) $(echo "${nodes}" | grep "control-plane" || true); do
    docker stop "${node}" >/dev/null && echo "  - Stopped ${node}"
  done
}

start_cluster() {
  local nodes
  nodes=$(get_cluster_nodes)
  [[ -z "${nodes}" ]] && { up_cluster; exit 0; }
  for node in $(echo "${nodes}" | grep "control-plane" || true) $(echo "${nodes}" | grep "worker" || true); do
    docker start "${node}" >/dev/null && echo "  - Started ${node}"
  done
  kubectl config use-context "kind-${CLUSTER_NAME}" >/dev/null 2>&1 || true
  for _ in {1..30}; do kubectl get nodes >/dev/null 2>&1 && break; sleep 2; done
  kubectl wait --for=condition=Ready nodes --all --timeout=120s
  kubectl rollout status deployment/ingress-nginx-controller -n ingress-nginx --timeout=120s || true
  kubectl rollout status deployment/mlflow-tracking -n mlops-infra --timeout=120s || true
  kubectl rollout status deployment/donegal-mica-api -n "${TESTING_NAMESPACE}" --timeout=120s || true
  kubectl rollout status deployment/donegal-mica-api -n "${PRODUCTION_NAMESPACE}" --timeout=120s || true
  bash scripts/k8s_status.sh info
}

delete_cluster() {
  if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    kind delete cluster --name "${CLUSTER_NAME}"
  fi
}

case "${ACTION}" in
  up|deploy|bootstrap) up_cluster ;;
  recreate|reset)      delete_cluster; up_cluster ;;
  start)               start_cluster ;;
  stop)                stop_cluster ;;
  delete|clean)        delete_cluster ;;
  tls|certs)           setup_tls_certificates ;;
  register-runner)     register_in_cluster_runner ;;
  *)
    echo "Usage: bash scripts/kind_cluster.sh {up|recreate|start|stop|delete|tls|register-runner}"
    exit 1
    ;;
esac
