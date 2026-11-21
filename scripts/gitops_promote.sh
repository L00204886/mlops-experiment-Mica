#!/usr/bin/env bash
# Stage 3 GitOps Promotion: Update the image tag in Kustomize manifests
# (k8s/base/kustomization.yaml & k8s/overlays/kind/kustomization.yaml),
# validate rendered manifests with `kubectl kustomize`, and commit back to main with [skip ci].

set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-l00204886/donegal-mica-api}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse HEAD 2>/dev/null || echo latest)}"
SHORT_SHA="${SHORT_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo "${IMAGE_TAG:0:7}")}"
COMMIT_AND_PUSH="${COMMIT_AND_PUSH:-true}"

for kfile in k8s/base/kustomization.yaml k8s/overlays/kind/kustomization.yaml; do
  if [[ -f "${kfile}" ]]; then
    sed -i.bak "s|newTag: .*|newTag: \"${IMAGE_TAG}\"|g" "${kfile}"
    rm -f "${kfile}.bak"
    echo "[gitops_promote] Updated ${kfile} -> newTag: \"${IMAGE_TAG}\""
  fi
done

# Validate Kustomize build output if kubectl is installed
if command -v kubectl >/dev/null 2>&1; then
  kubectl kustomize k8s/overlays/kind >/dev/null
  echo "[gitops_promote] Verified Kustomize overlay k8s/overlays/kind renders cleanly."
fi

if [[ "${COMMIT_AND_PUSH}" == "true" ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
  git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"

  if git diff --quiet k8s/ artifacts/reference_data.csv 2>/dev/null; then
    echo "[gitops_promote] No Kustomize manifest changes to commit."
  else
    git add k8s/base/kustomization.yaml k8s/overlays/kind/kustomization.yaml artifacts/reference_data.csv
    git commit -m "chore(gitops): promote ${IMAGE_NAME}:${SHORT_SHA} via Kustomize [skip ci]" || true
    git push origin HEAD:main || true
  fi
fi
