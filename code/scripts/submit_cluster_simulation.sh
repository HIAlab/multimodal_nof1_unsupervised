#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$PROJECT_DIR"

case "${1:-}" in
    embeddings) BATCH_SCRIPT=code/scripts/run_create_embeddings.sh ;;
    tests) BATCH_SCRIPT=code/scripts/run_calculate_test_results.sh ;;
    *)
        printf 'Usage: %s {embeddings|tests} DIMENSION SCENARIO INPUT_DIR OUTPUT_DIR [options]\n' "$0" >&2
        exit 2
        ;;
esac
shift

exec sbatch "$BATCH_SCRIPT" "$@"
