#!/bin/bash
#SBATCH --job-name=simulation-ae-tests
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=simulation-ae-tests-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

python_bin="${PYTHON_BIN:-$HOME/conda3/envs/multimodal/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

exec "$python_bin" -B -u code/scripts/cluster_simulation_tests.py "$@"
