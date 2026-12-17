#!/usr/bin/env bash
# Sync unified eqjepa workspace to Lambda NVIDIA A10 (24 GB VRAM, CUDA 13.0) via SSH,
# execute full GPU training (TwoScaleHJEPA v5 + 120-epoch 64-topology SeisGNO v1) and
# unified G01-G27 verification, and pull back checkpoints + certified telemetry JSON/NPZ.
#
# Usage (from WSL or Linux/macOS shell):
#   bash scripts/sync_and_run_lambda_a10.sh [ubuntu@170.9.21.84] [~/eqjepa_unified]

set -euo pipefail

REMOTE_HOST="${1:-ubuntu@170.9.17.255}"
REMOTE_DIR="${2:-/home/ubuntu/eqjepa_unified}"

echo "[1/4] Syncing unified eqjepa codebase & California catalog/spectra data to ${REMOTE_HOST}:${REMOTE_DIR} ..."
ssh -o StrictHostKeyChecking=accept-new "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}/results/l0_l3/data ${REMOTE_DIR}/results/l0_l3/roadmap_v2/l2 ${REMOTE_DIR}/results/l0_l3/checkpoints ${REMOTE_DIR}/results/agentic_psha ${REMOTE_DIR}/docs/agentic_psha/figures"
rsync -az --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  src scripts tests docs pyproject.toml README.md AGENTS.md \
  "${REMOTE_HOST}:${REMOTE_DIR}/"

rsync -az \
  results/l0_l3/data/california_catalog_declustered_vetted.csv \
  "${REMOTE_HOST}:${REMOTE_DIR}/results/l0_l3/data/california_catalog_declustered_vetted.csv"

rsync -az \
  results/l0_l3/roadmap_v2/l2/ \
  "${REMOTE_HOST}:${REMOTE_DIR}/results/l0_l3/roadmap_v2/l2/"

echo "[2/4] Bootstrapping remote Python environment & verifying NVIDIA A10 CUDA visibility ..."
ssh -o ServerAliveInterval=20 -o ServerAliveCountMax=10 "${REMOTE_HOST}" "set -euo pipefail
  cd ${REMOTE_DIR}
  nvidia-smi
  if [ ! -d .venv ]; then
    python3 -m venv .venv
  fi
  source .venv/bin/activate
  python -c 'import torch, numpy, scipy, matplotlib' 2>/dev/null || {
    pip install -q --upgrade pip
    pip install -q torch numpy scipy matplotlib
  }
  pip install -q -e . --no-deps
  python -c 'import torch; assert torch.cuda.is_available(), \"CUDA not available!\"; print(\"PyTorch CUDA GPU:\", torch.cuda.get_device_name(0))'
"

echo "[3/4] Running full A10 GPU training (L0 v5 + 120-epoch 64-topology SeisGNO v1) & G01-G27 verification ..."
ssh -o ServerAliveInterval=20 -o ServerAliveCountMax=10 "${REMOTE_HOST}" "set -euo pipefail
  cd ${REMOTE_DIR}
  source .venv/bin/activate
  export PYTHONPATH=\${PWD}/src:\${PYTHONPATH:-}
  export MPLBACKEND=Agg
  python scripts/train_unified_hjepa_seisgno_gpu.py --device cuda --amp --skip-l0-if-exists --l0-epochs 36 --seisgno-epochs 120 --n-train-topologies 64 --n-cal-topologies 18
  python -m unittest discover -s tests -v
  python scripts/run_seisgno_hjepa_verification.py --use-trained-checkpoints --device cuda
  python scripts/render_eq_jepa_seisgno_figures.py
  python scripts/build_eq_jepa_seisgno_html.py
"

echo "[4/4] Pulling trained A10 checkpoints & certified G01-G27 verification artifacts back to local workspace ..."
mkdir -p results/l0_l3/checkpoints results/agentic_psha docs/agentic_psha/figures
rsync -az "${REMOTE_HOST}:${REMOTE_DIR}/results/l0_l3/checkpoints/" results/l0_l3/checkpoints/
rsync -az "${REMOTE_HOST}:${REMOTE_DIR}/results/agentic_psha/" results/agentic_psha/
rsync -az "${REMOTE_HOST}:${REMOTE_DIR}/docs/agentic_psha/" docs/agentic_psha/

echo "ALL DONE: l0_hjepa_v5_unified.pt, seisgno_v1_unified.pt, and G01-G27 reports synced locally."
