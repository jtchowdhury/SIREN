#!/bin/bash
#SBATCH -J gammadis-timing
#SBATCH -p shared
#SBATCH -t 12:00:00
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH --exclusive
#SBATCH -o gammadis_timing_%j.log
#
# Timing of GammaDISFromSpline vs DISFromSpline (time_gamma_dis.py) on a node of its
# own, so other jobs do not distort the times.
#
#   sbatch run_timing.sh

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate siren-dev
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$CONDA_PREFIX/lib:${PYTHONPATH:-}
export SIREN_ROOT=${SIREN_ROOT:-$HOME/SIREN}
export LHAPDF_DATA_PATH=$(lhapdf-config --datadir)

cd "$SIREN_ROOT/resources/analysis" || exit 1
echo "node: $(hostname)   start: $(date)"
python time_gamma_dis.py --n 200 --n-spread 300
echo "done: $(date)"
