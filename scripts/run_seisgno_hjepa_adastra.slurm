#!/bin/bash
#SBATCH --job-name=eqjepa_seisgno
#SBATCH --account=cad17607
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=logs/eqjepa_seisgno_%A.out
#SBATCH --error=logs/eqjepa_seisgno_%A.err

set -euo pipefail
mkdir -p logs

source /lus/work/CT10/cad17607/SHARED/AL/venv/bin/activate.poverlay
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/opt/rocm-6.4.3/lib"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

python -m unittest discover -s tests -v
python scripts/run_seisgno_hjepa_verification.py
python scripts/run_deep_layer_audit.py
