#!/bin/bash
#SBATCH --job-name=simulation-ae-embeddings
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --array=0-9%4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if (( $# < 4 )); then
    printf 'Usage: %s {1|64} {no_effect|strong_effect} STUDY_DIR OUTPUT_DIR [--config FILE]\n' "$0" >&2
    exit 2
fi
dimension=$1
scenario=$2
study_dir=$3
output_dir=$4
shift 4
task="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
python_bin="${PYTHON_BIN:-$HOME/conda3/envs/multimodal/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

if [[ "$scenario" != no_effect && "$scenario" != strong_effect ]]; then
    printf 'Expected no_effect or strong_effect, got %s\n' "$scenario" >&2
    exit 2
fi
if [[ "$dimension" == 1 ]]; then
    script=src/AE_onedim/create_embeddings_AE_onedim.py
elif [[ "$dimension" == 64 ]]; then
    script=code/scripts/create_embeddings_AE.py
else
    printf 'Expected dimension 1 or 64, got %s\n' "$dimension" >&2
    exit 2
fi
exec "$python_bin" -B -u "$script" --config sim --study-dir "$study_dir" \
    --output-dir "$output_dir" --chunk "$task" --resume "$@"
