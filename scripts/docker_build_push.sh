#!/usr/bin/env bash
# Stage 3: Build Model-Baked ONNX Docker image and optionally push to Docker Hub
# when DOCKERHUB_USERNAME and DOCKERHUB_TOKEN are configured.

set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-l00204886/donegal-mica-api}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse HEAD 2>/dev/null || echo latest)}"

bash scripts/ensure_artifacts.sh

echo "[docker_build_push] Building ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest..."
docker build \
  -t "${IMAGE_NAME}:${IMAGE_TAG}" \
  -t "${IMAGE_NAME}:latest" \
  .

if [[ -n "${DOCKERHUB_USERNAME:-}" ]] && [[ -n "${DOCKERHUB_TOKEN:-}" ]]; then
  DOCKERHUB_USER_LOWER=$(echo "${DOCKERHUB_USERNAME}" | tr '[:upper:]' '[:lower:]')
  echo "[docker_build_push] Logging in to Docker Hub as ${DOCKERHUB_USER_LOWER}..."
  echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER_LOWER}" --password-stdin

  echo "[docker_build_push] Pushing ${IMAGE_NAME}:${IMAGE_TAG} and ${IMAGE_NAME}:latest..."
  docker push "${IMAGE_NAME}:${IMAGE_TAG}"
  docker push "${IMAGE_NAME}:latest"
else
  echo "[docker_build_push] DOCKERHUB_USERNAME / DOCKERHUB_TOKEN not set; skipping remote Docker Hub push."
fi
