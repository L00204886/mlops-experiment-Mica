#!/usr/bin/env bash
# Ensure artifacts/model.onnx and artifacts/reference_data.csv exist before Docker build or drift monitoring.

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ONNX_OUT="${ONNX_OUT:-artifacts/model.onnx}"
REFERENCE_OUT="${REFERENCE_OUT:-artifacts/reference_data.csv}"

if [[ ! -f "${ONNX_OUT}" ]] || [[ ! -f "${REFERENCE_OUT}" ]]; then
  echo "[ensure_artifacts] Missing ${ONNX_OUT} or ${REFERENCE_OUT}. Executing data + training pipeline..."
  "${PYTHON_BIN}" src/generate_data.py
  "${PYTHON_BIN}" src/clean_preprocess.py
  "${PYTHON_BIN}" src/train.py
else
  echo "[ensure_artifacts] Found existing ${ONNX_OUT} and ${REFERENCE_OUT}."
fi
