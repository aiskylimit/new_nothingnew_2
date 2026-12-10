#!/usr/bin/env bash
set -e

export OPSD_RANDOM_TEACHER_SOLUTION=False
TEACHER_MODE="baseline"
for arg in "$@"; do
    case "${arg}" in
        --random-teacher-solution)
            export OPSD_RANDOM_TEACHER_SOLUTION=True
            TEACHER_MODE="random_teacher"
            ;;
        -h|--help)
            echo "Usage: bash $0 [--random-teacher-solution]"
            echo "Without the flag, train baseline OPSD using each problem's own solution."
            echo "Train and evaluate Qwen3-8B on GPUs 2,3."
            exit 0
            ;;
        *)
            echo "Unknown argument: ${arg} (see --help)" >&2
            exit 2
            ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /mnt/local/uvenvs/opsd/bin/activate

# Must match the destinations in download.txt.
PROJECT_NAME="aiskylimit_new_nothingnew_2"
BASE_DIR="/mnt/local/${PROJECT_NAME}/OPSD"
export MODEL_ROOT="${BASE_DIR}/models"
export RAW_DATA_ROOT="${BASE_DIR}/data/raw"
export PREPARED_DATA_ROOT="${BASE_DIR}/data/processed"
MODEL_SIZE=8b
RUN_TAG="opsd_${TEACHER_MODE}_qwen3_${MODEL_SIZE}_2gpu_$(date +%Y%m%d_%H%M%S)_$$"
export OUTPUT_ROOT="${BASE_DIR}/outputs/${RUN_TAG}"
export RESULTS_ROOT="${BASE_DIR}/results/seed42/${RUN_TAG}"
export HF_HOME="${BASE_DIR}/.cache/huggingface"

# 8 examples x 2 GPUs x 2 accumulation steps = batch 32.
export CUDA_VISIBLE_DEVICES="2,3"
export NUM_PROCESSES=2
export PER_DEVICE_BATCH_8B=8
export GRADIENT_ACCUMULATION_8B=2
export EVAL_TENSOR_PARALLEL_SIZE=2
export VLLM_GPU_MEMORY_UTILIZATION=0.6
export GPU_MEMORY_UTILIZATION=0.9
export MAIN_PROCESS_PORT=auto
EVAL_BENCHMARKS=(aime25 aime26 hmmt25)

# Prepare only the datasets this run needs; keep already prepared data intact.
if [[ ! -d "${PREPARED_DATA_ROOT}/train" ]]; then
    python "${PROJECT_ROOT}/data/prepare_data.py" \
        --raw_root "${RAW_DATA_ROOT}" \
        --output_root "${PREPARED_DATA_ROOT}" \
        --only_train
fi
for dataset in "${EVAL_BENCHMARKS[@]}"; do
    if [[ ! -d "${PREPARED_DATA_ROOT}/eval/${dataset}" ]]; then
        python "${PROJECT_ROOT}/data/prepare_data.py" \
            --raw_root "${RAW_DATA_ROOT}" \
            --output_root "${PREPARED_DATA_ROOT}" \
            --only_eval "${dataset}"
    fi
done

# Train in the selected mode, then evaluate the selected benchmarks.
export SEED=42
export EVAL_SEED=42
export EVAL_VAL_N=12
export OVERWRITE_EVAL=0

echo "OPSD teacher mode: ${TEACHER_MODE}"
echo "Training output: ${OUTPUT_ROOT}"
echo "Evaluation results: ${RESULTS_ROOT}"
bash "${PROJECT_ROOT}/scripts/run_training.sh" opsd "${MODEL_SIZE}"

EVAL_DATASETS="${EVAL_BENCHMARKS[*]}" EVAL_SKIP_SUMMARY=0 \
    bash "${PROJECT_ROOT}/eval/run_eval_matrix.sh" "${MODEL_SIZE}" opsd
