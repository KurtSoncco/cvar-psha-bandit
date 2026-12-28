#!/usr/bin/env bash
# Stage 3 From-Scratch GPU Runner (Lambda Cloud / Single GPU Session)
# Reconciled with PR #5 (AGENTS.md §0, audit/H9_REVIEW.md, audit/PLAN_GATE_C_AMENDMENT.md).
#
# Supports two execution modes:
#   1. Default (Option A - Exploratory + Pre-2019 Rolling-Origin CV, git push held):
#        bash scripts/run_stage3_lambda_gpu.sh exploratory
#      Executes:
#        - L2-L5 physical action-consequence & 752-row zero-shot IDA probes -> results/stage3_l2l5_physics_and_probes.json
#        - Full from-scratch L0 controls + 1984-2015 -> 2016-2018 CA dev + 6 contiguous 1998-2015 CA folds
#          + exploratory Look #2 disambiguation on 2024-2026 CA & 2018-2025 CSEP Italy
#          -> results/stage3_exploratory_rolling_and_gatec_eval.json
#
#   2. Strict Pre-2019 Only (Option B - Leaves >=2019 CA & 2018-2025 Italy untouched):
#        bash scripts/run_stage3_lambda_gpu.sh pre2019
#      Executes:
#        - L2-L5 physical action-consequence & 752-row zero-shot IDA probes -> results/stage3_l2l5_physics_and_probes.json
#        - Strictly <2019 L0 controls + 1984-2015 -> 2016-2018 CA dev + 6 contiguous 1998-2015 CA folds (--pre2019-only)
#          -> results/stage3_pre2019_rolling_eval.json

set -euo pipefail

MODE="${1:-exploratory}"
SEEDS="${SEEDS:-8}"
EPOCHS_STAGE1="${EPOCHS_STAGE1:-40}"
EPOCHS_READOUT="${EPOCHS_READOUT:-32}"
DEVICE="${DEVICE:-cuda}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PY=".venv/Scripts/python.exe"
else
  PY="python3"
fi

mkdir -p results logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="logs/stage3_${MODE}_${STAMP}.log"

echo "==================================================================" | tee -a "${LOG_FILE}"
echo "[Stage 3 From-Scratch GPU Runner] UTC Start: ${STAMP}"              | tee -a "${LOG_FILE}"
echo "Mode: ${MODE} | Device: ${DEVICE} | Seeds: ${SEEDS}"                | tee -a "${LOG_FILE}"
echo "Epochs Stage-1 SSL: ${EPOCHS_STAGE1} | Readout: ${EPOCHS_READOUT}"  | tee -a "${LOG_FILE}"
echo "Python: ${PY} | Git HEAD: $(git rev-parse --short HEAD || echo NA)" | tee -a "${LOG_FILE}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "${LOG_FILE}"
fi
echo "==================================================================" | tee -a "${LOG_FILE}"

# 1. Fast deterministic L2-L5 physical action-consequence & zero-shot 752-row IDA transfer suite
"${PY}" scripts/run_stage3_from_scratch_benchmark.py \
  --suite l2l5_cpu \
  --ac3-reps 3 \
  --out results/stage3_l2l5_physics_and_probes.json 2>&1 | tee -a "${LOG_FILE}"

# 2. L0 from-scratch Disjoint-Block Causal Temporal JEPA + B1_ml-nested anisotropic readout benchmark
if [[ "${MODE}" == "pre2019" ]]; then
  "${PY}" scripts/run_stage3_from_scratch_benchmark.py \
    --suite pre2019_l0 \
    --pre2019-only \
    --device "${DEVICE}" \
    --seeds "${SEEDS}" \
    --epochs-stage1 "${EPOCHS_STAGE1}" \
    --epochs-readout "${EPOCHS_READOUT}" \
    --out results/stage3_pre2019_rolling_eval.json 2>&1 | tee -a "${LOG_FILE}"
elif [[ "${MODE}" == "exploratory" ]]; then
  "${PY}" scripts/run_stage3_from_scratch_benchmark.py \
    --suite full_exploratory_l0 \
    --device "${DEVICE}" \
    --seeds "${SEEDS}" \
    --epochs-stage1 "${EPOCHS_STAGE1}" \
    --epochs-readout "${EPOCHS_READOUT}" \
    --out results/stage3_exploratory_rolling_and_gatec_eval.json 2>&1 | tee -a "${LOG_FILE}"
else
  echo "Unknown mode '${MODE}'. Expected 'exploratory' or 'pre2019'." >&2
  exit 2
fi

echo "[Stage 3 From-Scratch GPU Runner] Completed cleanly at $(date -u +%Y%m%dT%H%M%SZ). Log: ${LOG_FILE}" | tee -a "${LOG_FILE}"
