#!/usr/bin/env bash
set -e

usage() {
    echo "Usage: bash $0 <training-output-dir>"
    echo "Evaluate saved FAI-OPSD Qwen3-4B checkpoints on GPUs 0,1,2,3; no training."
    echo "Use the directory printed as 'Training output:' by the original run."
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
if [[ $# -ne 1 || ! -d "${1%/}/opsd/opsd_qwen3_4b_paper" ]]; then
    echo "Expected an existing training output directory containing opsd/opsd_qwen3_4b_paper." >&2
    usage >&2
    exit 2
fi
export OUTPUT_ROOT="$(cd "$1" && pwd)"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /mnt/local/uvenvs/fai/bin/activate

# Must match the destinations in download.txt.
PROJECT_NAME="aiskylimit_new_nothingnew_2"
BASE_DIR="/mnt/local/${PROJECT_NAME}/OPSD"
export MODEL_ROOT="${BASE_DIR}/models"
export PREPARED_DATA_ROOT="${BASE_DIR}/data/processed"
export HF_HOME="${BASE_DIR}/.cache/huggingface"

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export EVAL_TENSOR_PARALLEL_SIZE=4
export GPU_MEMORY_UTILIZATION=0.9
EVAL_BENCHMARKS=(aime25 aime26 hmmt25)

for dataset in "${EVAL_BENCHMARKS[@]}"; do
    if [[ ! -d "${PREPARED_DATA_ROOT}/eval/${dataset}" ]]; then
        python "${PROJECT_ROOT}/data/prepare_data.py" \
            --raw_root "${BASE_DIR}/data/raw" \
            --output_root "${PREPARED_DATA_ROOT}" \
            --only_eval "${dataset}"
    fi
done

export EVAL_SEED=42
export EVAL_VAL_N=12
export OVERWRITE_EVAL=0
export RESULTS_ROOT="${BASE_DIR}/results/eval_seed${EVAL_SEED}/$(basename "${OUTPUT_ROOT}")"

echo "Checkpoint output: ${OUTPUT_ROOT}"
echo "Evaluation results: ${RESULTS_ROOT}"
EVAL_DATASETS="${EVAL_BENCHMARKS[*]}" EVAL_SKIP_SUMMARY=0 \
    bash "${PROJECT_ROOT}/eval/run_eval_matrix.sh" 4b opsd
