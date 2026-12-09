#!/bin/bash
#SBATCH --job-name=simulation-ae-embeddings
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=juliana.schneider@hpi.de
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --array=0-9%4
#SBATCH --export=ALL
#SBATCH --output=logs/%A_%a.log

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd -- "$PROJECT_DIR"

if (( $# < 4 )); then
    printf 'Usage: %s {1|64} {no_effect|strong_effect} STUDY_DIR OUTPUT_DIR [--config FILE]\n' "$0" >&2
    exit 2
fi

DIMENSION=$1
SCENARIO=$2
STUDY_DIR=$3
OUTPUT_DIR=$4
shift 4

CHUNK="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

if [[ "$SCENARIO" != no_effect && "$SCENARIO" != strong_effect ]]; then
    printf 'Expected no_effect or strong_effect, got %s\n' "$SCENARIO" >&2
    exit 2
fi

case "$DIMENSION" in
    1) EMBEDDINGS_SCRIPT=src/AE_onedim/create_embeddings_AE_onedim.py ;;
    64) EMBEDDINGS_SCRIPT=code/scripts/create_embeddings_AE.py ;;
    *)
        printf 'Expected dimension 1 or 64, got %s\n' "$DIMENSION" >&2
        exit 2
        ;;
esac

if [[ -n "${CONDA_ENV:-}" || -z "${CONDA_PREFIX:-}" ]]; then
    # Activate on the compute node so submission also works from the login node.
    set +u
    source "$HOME/conda3/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-miss_adapt_pymc_env}"
    set -u
fi
printf 'Python: %s/bin/python\n' "$CONDA_PREFIX"

srun --ntasks=1 --cpus-per-task="$OMP_NUM_THREADS" --cpu-bind=none \
    "$CONDA_PREFIX/bin/python" -B -u "$PROJECT_DIR/$EMBEDDINGS_SCRIPT" \
    --config sim \
    --study-dir "$STUDY_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --chunk "$CHUNK" \
    --resume \
    "$@"
