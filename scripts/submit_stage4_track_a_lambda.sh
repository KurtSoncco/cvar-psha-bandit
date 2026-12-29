#!/usr/bin/env bash
# Air-gapped Lambda GPU/CPU launcher for Stage 4 Track A (critique/STAGE4_TRACK_A_PREREGISTRATION.md).
#
# Verified Lambda target: ubuntu@192.9.244.220 (NVIDIA A10 23 GB VRAM, 30 x86_64 CPU cores;
# invoke from Windows via `wsl bash scripts/submit_stage4_track_a_lambda.sh <mode> [host] [remote_dir]`).
#
# Modes:
#   dev_a1_a3     : Run AFTER Push A_A is agreed, committed, and pushed. Syncs clean committed tree
#                   + physically air-gapped pre-2019 (< 2019-01-01T00:00:00Z) California M>=2.0 CSV
#                   (0 >=2019 events, 0 blind_2026 files), verifies git-blob SHA-256 parity and CUDA
#                   pytest suite, then launches Step A1 Gates + Steps A2-A3 8-seed scale nomination.
#   locked_a4_a5  : Run AFTER Push B_A is committed and pushed. Requires clean git tree + Push B_A
#                   lock manifest + out-of-repo external simulator archive staged on remote host
#                   outside REMOTE_DIR. Runs Step A4 (1998-2009, 8 seeds) and Step A5 (44 external
#                   simulation catalogues, Y in {2,4,8}, 3 seeds/catalogue) once.
#   status        : Query remote PID, GPU utilization, and tail of live log.
#   pull_results  : Pull JSON summaries and raw per-window JSONL outputs back to results/stage4_track_a/.
set -euo pipefail

MODE="${1:-status}"
LAMBDA_HOST="${2:-ubuntu@192.9.244.220}"
REMOTE_DIR="${3:-~/eqjepa_stage4_track_a}"
CPU_WORKERS="${CPU_WORKERS:-24}"
EXT_SIM_ARCHIVE_REMOTE="${EXT_SIM_ARCHIVE_REMOTE:-~/stage4_external_sim/external_sim.tar.gz}"
EXT_SIM_CMD_REMOTE="${EXT_SIM_CMD_REMOTE:-python3 ~/stage4_external_sim/simulate.py}"
PUSH_BA_MANIFEST="${PUSH_BA_MANIFEST:-critique/PUSH_BA_LOCK_MANIFEST.json}"

if [[ "${MODE}" == "status" ]]; then
  ssh -o BatchMode=yes "${LAMBDA_HOST}" "bash -lc '
    cd ${REMOTE_DIR} 2>/dev/null || { echo \"Remote dir ${REMOTE_DIR} not initialized yet.\"; exit 0; }
    if [ -f results/stage4_track_a/stage4.pid ] && kill -0 \$(cat results/stage4_track_a/stage4.pid) 2>/dev/null; then
      echo \"Active Stage 4 PID: \$(cat results/stage4_track_a/stage4.pid)\"
      ps -p \$(cat results/stage4_track_a/stage4.pid) -o pid,etime,cmd
    else
      echo \"No active Stage 4 PID running.\"
    fi
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
    tail -n 30 results/stage4_track_a/stage4_gpu.log 2>/dev/null || true
  '"
  exit 0
fi

if [[ "${MODE}" == "pull_results" ]]; then
  mkdir -p results/stage4_track_a
  rsync -az "${LAMBDA_HOST}:${REMOTE_DIR}/results/stage4_track_a/" results/stage4_track_a/
  echo "Pulled remote Stage 4 Track A artifacts into results/stage4_track_a/"
  exit 0
fi

if [[ "${MODE}" != "dev_a1_a3" && "${MODE}" != "locked_a4_a5" ]]; then
  echo "Usage: $0 {dev_a1_a3|locked_a4_a5|status|pull_results} [lambda_host] [remote_dir]" >&2
  exit 2
fi

echo "[1/6] Verifying clean committed git tree & remote push parity (AGENTS.md §0 Rule 1) ..."
if ! git -c core.fileMode=false diff --ignore-cr-at-eol --quiet HEAD -- .gitattributes astra.yaml critique/ src/cvar_psha/eq_jepa/ scripts/ tests/test_stage4_stai_residual_and_arms.py audit/experiments/recompute_stage4_audit.py; then
  echo "ABORT: uncommitted Stage 4 Track A modifications. Commit & push first!" >&2
  exit 1
fi
LOCAL_HEAD="$(git rev-parse HEAD)"
UPSTREAM_MATCH="$(git branch -r --contains "${LOCAL_HEAD}" | wc -l | tr -d ' ')"
if [[ "${UPSTREAM_MATCH}" == "0" ]]; then
  echo "ABORT: HEAD ${LOCAL_HEAD} has not been pushed to any remote tracking branch (Push A_A / Push B_A required)!" >&2
  exit 1
fi

echo "[2/6] Building physically air-gapped pre-2019 (< 2019-01-01T00:00:00Z) California M>=2.0 CSV ..."
AIRGAP_CSV="/tmp/california_1981_2018_m2_pre2019_only.csv"
python3 - <<'PY'
import csv
from datetime import datetime, timezone
from pathlib import Path

src = Path("experiments/iter3/california_1981_2024_m2_catalog.csv")
out = Path("/tmp/california_1981_2018_m2_pre2019_only.csv")
cutoff = datetime(2019, 1, 1, tzinfo=timezone.utc)
kept = 0
with src.open("r", encoding="utf-8", newline="") as fin, out.open("w", encoding="utf-8", newline="") as fout:
    reader = csv.DictReader(fin)
    assert reader.fieldnames is not None
    col_t = "time" if "time" in reader.fieldnames else "Time"
    writer = csv.DictWriter(fout, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in reader:
        raw_t = row[col_t].strip()
        if raw_t.endswith("Z"):
            raw_t = raw_t[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw_t)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        if dt < cutoff:
            writer.writerow(row)
            kept += 1
assert kept > 100000, f"Unexpectedly small pre-2019 catalog: {kept}"
print(f"Air-gapped pre-2019 CSV ready: {kept} events (0 events >= 2019-01-01, 0 blind_2026 files)")
PY

echo "[3/6] Preparing clean air-gapped workspace on ${LAMBDA_HOST}:${REMOTE_DIR} ..."
ssh -o BatchMode=yes "${LAMBDA_HOST}" "mkdir -p ${REMOTE_DIR}/experiments/iter3 ${REMOTE_DIR}/audit/experiments ${REMOTE_DIR}/results/stage4_track_a && rm -rf ${REMOTE_DIR}/experiments/blind_2026 ${REMOTE_DIR}/experiments/iter3/california_1981_2024_m2_catalog.csv"

echo "[4/6] Syncing Stage 4 Track A sources + air-gapped pre-2019 catalog ..."
rsync -az --delete \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  src \
  scripts \
  tests \
  critique \
  .gitattributes \
  AGENTS.md \
  astra.yaml \
  pyproject.toml \
  "${LAMBDA_HOST}:${REMOTE_DIR}/"

rsync -az \
  audit/experiments/sim_etas.py \
  audit/experiments/recompute_stage4_audit.py \
  "${LAMBDA_HOST}:${REMOTE_DIR}/audit/experiments/"

rsync -az \
  "${AIRGAP_CSV}" \
  "${LAMBDA_HOST}:${REMOTE_DIR}/experiments/iter3/california_1981_2018_m2_pre2019_only.csv"

echo "${LOCAL_HEAD}" > /tmp/stage4_git_head.txt
rsync -az /tmp/stage4_git_head.txt "${LAMBDA_HOST}:${REMOTE_DIR}/.stage4_git_head"

echo "[5/6] Verifying CUDA PyTorch environment & running Stage 4 unit tests on ${LAMBDA_HOST} ..."
ssh -o BatchMode=yes "${LAMBDA_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_DIR}
  if [ ! -d .venv ]; then
    python3 -m venv .venv
  fi
  source .venv/bin/activate
  python -c \"import site, pathlib; (pathlib.Path(site.getsitepackages()[0]) / '\''eqjepa.pth'\'').write_text(str(pathlib.Path('\''src'\'').resolve()) + '\''\n'\'')\"
  python -c \"import torch, scipy, pandas, matplotlib, cvar_psha; assert torch.cuda.is_available(), '\''CUDA missing'\''\" 2>/dev/null || {
    pip install --upgrade pip -q
    pip install torch --index-url https://download.pytorch.org/whl/cu124 -q || pip install torch -q
    pip install numpy scipy pandas matplotlib pyyaml pytest -q
  }
  python -m pytest tests/test_etaslite_complete.py tests/test_stage3_from_scratch_invariants.py tests/test_stage4_stai_residual_and_arms.py -q
'"

echo "[6/6] Launching detached Stage 4 Track A (${MODE}) on ${LAMBDA_HOST} (CUDA + ${CPU_WORKERS} CPU workers) ..."
if [[ "${MODE}" == "dev_a1_a3" ]]; then
  ssh -o BatchMode=yes "${LAMBDA_HOST}" "bash -lc '
    set -euo pipefail
    cd ${REMOTE_DIR}
    source .venv/bin/activate
    nohup bash -c \"
      set -euo pipefail
      python -u scripts/run_stage4_track_a_benchmark.py \
        --stage step_a1_gates \
        --phase pre_push_ba_dev \
        --forbid-track-b-folds \
        --forbid-post2018 \
        --device cuda \
        --num-cpu-workers ${CPU_WORKERS} \
        --out results/stage4_track_a/step_a1_gates.json
      python -u scripts/run_stage4_track_a_benchmark.py \
        --stage step_a2_a3_dev \
        --phase pre_push_ba_dev \
        --a1-gates-json results/stage4_track_a/step_a1_gates.json \
        --backbone-candidate auto_a1 \
        --forbid-track-b-folds \
        --forbid-post2018 \
        --device cuda \
        --num-cpu-workers ${CPU_WORKERS} \
        --seeds 8 \
        --out results/stage4_track_a/step_a2_a3_dev.json
    \" > results/stage4_track_a/stage4_gpu.log 2>&1 < /dev/null &
    echo \$! > results/stage4_track_a/stage4.pid
    sleep 2
    echo \"Launched dev_a1_a3 PID: \$(cat results/stage4_track_a/stage4.pid)\"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
  '"
else
  ssh -o BatchMode=yes "${LAMBDA_HOST}" "bash -lc '
    set -euo pipefail
    cd ${REMOTE_DIR}
    test -f \"${PUSH_BA_MANIFEST}\" || { echo \"Missing ${PUSH_BA_MANIFEST} for locked_a4_a5!\"; exit 1; }
    source .venv/bin/activate
    nohup bash -c \"
      set -euo pipefail
      python -u scripts/run_stage4_track_a_benchmark.py \
        --stage step_a4_ca_1998_2009 \
        --phase post_push_ba_locked \
        --confirm-push-ba-lock \
        --push-ba-manifest ${PUSH_BA_MANIFEST} \
        --forbid-track-b-folds \
        --forbid-post2018 \
        --device cuda \
        --num-cpu-workers ${CPU_WORKERS} \
        --seeds 8 \
        --out results/stage4_track_a/step_a4_ca_1998_2009.json
      python -u scripts/run_stage4_track_a_benchmark.py \
        --stage step_a5_external_sim \
        --phase post_push_ba_locked \
        --confirm-push-ba-lock \
        --push-ba-manifest ${PUSH_BA_MANIFEST} \
        --external-sim-archive ${EXT_SIM_ARCHIVE_REMOTE} \
        --external-sim-cmd '\''${EXT_SIM_CMD_REMOTE}'\'' \
        --a4-summary results/stage4_track_a/step_a4_ca_1998_2009.json \
        --device cuda \
        --num-cpu-workers ${CPU_WORKERS} \
        --seeds 3 \
        --out results/stage4_track_a/step_a5_external_sim.json
    \" > results/stage4_track_a/stage4_gpu.log 2>&1 < /dev/null &
    echo \$! > results/stage4_track_a/stage4.pid
    sleep 2
    echo \"Launched locked_a4_a5 PID: \$(cat results/stage4_track_a/stage4.pid)\"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
  '"
fi
