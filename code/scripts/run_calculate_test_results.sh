#!/bin/bash
#SBATCH --job-name=simulation-ae-tests
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=juliana.schneider@hpi.de
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --export=ALL
#SBATCH --output=simulation-ae-tests-%j.log

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$PROJECT_DIR"

if (( $# < 4 )); then
    printf 'Usage: %s {1|64} {no_effect|strong_effect} EMBEDDINGS_DIR OUTPUT_DIR [options]\n' "$0" >&2
    exit 2
fi

DIMENSION=$1
SCENARIO=$2
EMBEDDINGS_DIR=$3
OUTPUT_DIR=$4
shift 4

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

# Run directly in the single-task batch allocation to avoid a separate Slurm job step.
exec python -B -u "$PROJECT_DIR/code/scripts/cluster_simulation_tests.py" \
    "$DIMENSION" \
    "$SCENARIO" \
    "$EMBEDDINGS_DIR" \
    "$OUTPUT_DIR" \
    "$@"
