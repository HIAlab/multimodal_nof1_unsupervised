#!/bin/bash
set -euo pipefail

case "${1:-}" in
    embeddings) batch=code/scripts/run_create_embeddings.sh ;;
    tests) batch=code/scripts/run_calculate_test_results.sh ;;
    *)
        printf 'Usage: %s {embeddings|tests} DIMENSION SCENARIO INPUT_DIR OUTPUT_DIR [options]\n' "$0" >&2
        exit 2
        ;;
esac
shift
exec sbatch "$batch" "$@"
