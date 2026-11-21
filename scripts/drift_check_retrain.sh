#!/usr/bin/env bash
# Stage 4 Continuous Monitoring & Retraining:
# Runs Evidently drift check against artifacts/reference_data.csv and triggers
# 2-train-register.yml via GitHub CLI (`gh workflow run`) if drift is detected.

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SIMULATE_DRIFT="${SIMULATE_DRIFT:-true}"
TRIGGER_WORKFLOW="${TRIGGER_WORKFLOW:-false}"
REFERENCE_CSV="${REFERENCE_CSV:-artifacts/reference_data.csv}"
REPORT_HTML="${REPORT_HTML:-artifacts/drift_report.html}"

PYTHON_BIN="${PYTHON_BIN}" bash scripts/ensure_artifacts.sh

SIM_FLAG=""
if [[ "${SIMULATE_DRIFT}" == "true" ]]; then
  SIM_FLAG="--simulate-drift"
fi

echo "[drift_check_retrain] Running Evidently drift detection (SIMULATE_DRIFT=${SIMULATE_DRIFT})..."
SUMMARY_JSON=$(
  "${PYTHON_BIN}" src/drift_monitor.py \
    --reference-csv "${REFERENCE_CSV}" \
    --report-html "${REPORT_HTML}" \
    ${SIM_FLAG} \
    --no-exit-code
)
echo "${SUMMARY_JSON}"

DRIFT_DETECTED=$(
  "${PYTHON_BIN}" -c "import json, sys; data = json.loads(sys.stdin.read()); print('true' if data.get('drift_detected') else 'false')" <<< "${SUMMARY_JSON}"
)
DRIFTED_SHARE=$(
  "${PYTHON_BIN}" -c "import json, sys; data = json.loads(sys.stdin.read()); print(data.get('drifted_columns_share', 0.0))" <<< "${SUMMARY_JSON}"
)

echo "[drift_check_retrain] drift_detected=${DRIFT_DETECTED} | drifted_columns_share=${DRIFTED_SHARE}"

if [[ "${DRIFT_DETECTED}" == "true" ]] && [[ "${TRIGGER_WORKFLOW}" == "true" ]]; then
  if command -v gh >/dev/null 2>&1 && [[ -n "${GH_TOKEN:-}" ]]; then
    echo "[drift_check_retrain] Drift exceeds threshold! Triggering 2-train-register.yml on main..."
    gh workflow run 2-train-register.yml \
      --ref main \
      -f trigger_reason="automated_drift_retrain_share_${DRIFTED_SHARE}"
  else
    echo "[drift_check_retrain] Drift detected, but gh CLI or GH_TOKEN not available to dispatch remote workflow."
  fi
fi
