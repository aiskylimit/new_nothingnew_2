#!/usr/bin/env bash
set -e

usage() {
    echo "Usage: bash $0 [training-output-dir]"
    echo "No argument: train FAI-OPSD Qwen3-4B (seed 42, lambda 5 by default), then evaluate."
    echo "Pass the directory printed as 'Training output:' to evaluate an existing run only."
    echo "Training and each evaluation use GPUs 0,1,2,3."
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
if [[ $# -gt 1 || ( $# -eq 1 && ! -d "${1%/}/opsd/opsd_qwen3_4b_paper" ) ]]; then
    echo "Expected an existing training output directory containing opsd/opsd_qwen3_4b_paper." >&2
    usage >&2
    exit 2
fi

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

if [[ $# -eq 0 ]]; then
    export SEED=42
    export NUM_PROCESSES=4
    export PER_DEVICE_BATCH_4B=8
    export GRADIENT_ACCUMULATION_4B=1
    export FAI_LAMBDA="${FAI_LAMBDA:-5.0}"
    export FAI_LOG_STATS="${FAI_LOG_STATS:-1}"
    RUN_STAMP="$(date +%Y%m%d_%H%M%S)_$$"
    export OUTPUT_ROOT="${BASE_DIR}/outputs/fai_opsd_qwen3_4b_4gpu_train_seed${SEED}_lambda${FAI_LAMBDA}_${RUN_STAMP}"
    if [[ ! -d "${PREPARED_DATA_ROOT}/train" ]]; then
        python "${PROJECT_ROOT}/data/prepare_data.py" \
            --raw_root "${BASE_DIR}/data/raw" \
            --output_root "${PREPARED_DATA_ROOT}" \
            --only_train
    fi
    echo "Training output: ${OUTPUT_ROOT}"
    bash "${PROJECT_ROOT}/scripts/run_training.sh" opsd 4b
else
    OUTPUT_ROOT="$(cd "$1" && pwd)"
    export OUTPUT_ROOT
fi

export RESULTS_ROOT="${BASE_DIR}/results/eval_seed${EVAL_SEED}/$(basename "${OUTPUT_ROOT}")"

echo "Checkpoint output: ${OUTPUT_ROOT}"
echo "Evaluation results: ${RESULTS_ROOT}"
EVAL_DATASETS="${EVAL_BENCHMARKS[*]}" EVAL_SKIP_SUMMARY=0 \
    bash "${PROJECT_ROOT}/eval/run_eval_matrix.sh" 4b opsd
