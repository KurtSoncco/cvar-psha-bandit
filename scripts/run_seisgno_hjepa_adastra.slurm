#!/bin/bash
#SBATCH --job-name=eqjepa_seisgno_unified
#SBATCH --account=cad17607
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/eqjepa_seisgno_%A.out
#SBATCH --error=logs/eqjepa_seisgno_%A.err

set -euo pipefail
mkdir -p logs

source /lus/work/CT10/cad17607/SHARED/AL/venv/bin/activate.poverlay
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/opt/rocm-6.4.3/lib"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

# 1. Real GPU training: unfrozen TwoScaleHJEPA (v5) + 64-topology 120-epoch SeisGNO (v1) + conformal calibration
python scripts/train_unified_hjepa_seisgno_gpu.py --device cuda --amp

# 2. Full unit suite & unified G01-G27 verification
python -m unittest discover -s tests -v
python scripts/run_seisgno_hjepa_verification.py
python scripts/render_eq_jepa_seisgno_figures.py
python scripts/build_eq_jepa_seisgno_html.py
