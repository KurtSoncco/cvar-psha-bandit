#!/usr/bin/env bash
# Syncs ONLY the committed Stage 2 codebase and a physically air-gapped strictly pre-2019
# California M>=2.0 catalog (< 2019-01-01T00:00:00Z) to Lambda GPU host (ubuntu@64.181.248.85).
# Zero >= 2019 H9 test events and zero blind_2026 files ever touch the remote disk (AGENTS.md §0 Rule 2).
set -euo pipefail

LAMBDA_HOST="${1:-ubuntu@64.181.248.85}"
REMOTE_DIR="${2:-~/eqjepa_stage2}"
SEEDS="${3:-8}"

echo "[1/5] Generating physically air-gapped pre-2019 (< 2019-01-01T00:00:00Z) California M>=2.0 catalog ..."
AIRGAP_CSV="/tmp/california_1981_2018_m2_pre2019_only.csv"
python3 - <<'PY'
import pandas as pd
from pathlib import Path

src = Path("experiments/iter3/california_1981_2024_m2_catalog.csv")
df = pd.read_csv(src)
col_t = "time" if "time" in df.columns else "Time"
ts = pd.to_datetime(df[col_t], format="mixed", utc=True)
df_pre19 = df[ts < pd.Timestamp("2019-01-01T00:00:00Z")].copy()
assert len(df_pre19) > 100000, f"Unexpectedly small pre-2019 catalog: {len(df_pre19)}"
out = Path("/tmp/california_1981_2018_m2_pre2019_only.csv")
df_pre19.to_csv(out, index=False)
print(f"Air-gapped pre-2019 catalog written: {len(df_pre19)} events (0 events >= 2019-01-01)")
PY

echo "[2/5] Creating clean remote directory structure on ${LAMBDA_HOST}:${REMOTE_DIR} ..."
ssh -o BatchMode=yes "${LAMBDA_HOST}" "mkdir -p ${REMOTE_DIR}/experiments/iter3 ${REMOTE_DIR}/audit/experiments ${REMOTE_DIR}/results/stage2_lambda && rm -f ${REMOTE_DIR}/experiments/iter3/california_1981_2024_m2_catalog.csv"

echo "[3/5] Syncing Stage 2 codebase + air-gapped pre-2019 catalog (zero >=2019 or blind_2026 files) ..."
rsync -az --delete \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  src \
  scripts \
  tests \
  critique \
  AGENTS.md \
  pyproject.toml \
  "${LAMBDA_HOST}:${REMOTE_DIR}/"

rsync -az \
  audit/experiments/sim_etas.py \
  "${LAMBDA_HOST}:${REMOTE_DIR}/audit/experiments/"

rsync -az \
  "${AIRGAP_CSV}" \
  "${LAMBDA_HOST}:${REMOTE_DIR}/experiments/iter3/california_1981_2018_m2_pre2019_only.csv"

# Sync git HEAD commit hash marker so remote provenance manifest records exact local commit SHA
git rev-parse HEAD > /tmp/stage2_git_head.txt
rsync -az /tmp/stage2_git_head.txt "${LAMBDA_HOST}:${REMOTE_DIR}/.stage2_git_head"

echo "[4/5] Ensuring Python venv + CUDA PyTorch + passing all unit tests on ${LAMBDA_HOST} ..."
ssh -o BatchMode=yes "${LAMBDA_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_DIR}
  if [ ! -d .venv ]; then
    python3 -m venv .venv
  fi
  source .venv/bin/activate
  python -c \"import torch, scipy, pandas; assert torch.cuda.is_available(), '\''CUDA missing'\''\" 2>/dev/null || {
    pip install --upgrade pip -q
    pip install torch --index-url https://download.pytorch.org/whl/cu124 -q || pip install torch -q
    pip install numpy scipy pandas pyyaml pytest -q
  }
  python -m pytest tests/test_etaslite_complete.py tests/test_stage2_true_jepa_and_b1_etas.py -q
'"

echo "[5/5] Launching detached Stage 2 GPU job on ${LAMBDA_HOST} (seeds=${SEEDS}) ..."
ssh -o BatchMode=yes "${LAMBDA_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_DIR}
  source .venv/bin/activate
  if [ -f results/stage2_lambda/stage2.pid ] && kill -0 \$(cat results/stage2_lambda/stage2.pid) 2>/dev/null; then
    echo \"Existing Stage 2 PID \$(cat results/stage2_lambda/stage2.pid) is running; stopping before clean launch...\"
    kill \$(cat results/stage2_lambda/stage2.pid) || true
    sleep 2
  fi
  nohup python -u scripts/run_stage2_true_jepa_and_action_consequence.py \
    --stage all \
    --device cuda \
    --seeds ${SEEDS} \
    --epochs-stage1 28 \
    --epochs-readout 16 \
    --out-dir results/stage2_lambda \
    > results/stage2_lambda/stage2_gpu.log 2>&1 < /dev/null &
  echo \$! > results/stage2_lambda/stage2.pid
  sleep 3
  echo \"Launched detached PID: \$(cat results/stage2_lambda/stage2.pid)\"
  ps -p \$(cat results/stage2_lambda/stage2.pid) -o pid,etime,cmd
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
  head -n 25 results/stage2_lambda/stage2_gpu.log || true
'"
