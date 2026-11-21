#!/usr/bin/env bash
# Stage 2: Ensure cleaned dataset exists (fallback for standalone/drift triggers)
# and run model training, MLflow lineage logging, R2 >= 0.80 gate, and ONNX export.

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CLEAN_CSV="${CLEAN_CSV:-data/processed/clean_mica.csv}"
RAW_CSV="${RAW_CSV:-data/raw/mica_houses.csv}"
ONNX_OUT="${ONNX_OUT:-artifacts/model.onnx}"
REFERENCE_OUT="${REFERENCE_OUT:-artifacts/reference_data.csv}"
MIN_R2="${MIN_R2:-0.80}"

if [[ ! -f "${CLEAN_CSV}" ]]; then
  echo "[train_pipeline] Cleaned dataset not found at ${CLEAN_CSV}. Generating and cleaning raw dataset..."
  "${PYTHON_BIN}" src/generate_data.py --output "${RAW_CSV}" --rows 500 --seed 42
  "${PYTHON_BIN}" src/clean_preprocess.py --input "${RAW_CSV}" --output "${CLEAN_CSV}"
fi

echo "[train_pipeline] Running Stage 2 model training, MLflow tracking, R2 quality gate (${MIN_R2}), and ONNX export..."
"${PYTHON_BIN}" src/train.py \
  --input "${CLEAN_CSV}" \
  --onnx-out "${ONNX_OUT}" \
  --reference-out "${REFERENCE_OUT}" \
  --min-r2 "${MIN_R2}"
