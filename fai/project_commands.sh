#!/usr/bin/env bash
set -e

for arg in "$@"; do
    case "${arg}" in
        -h|--help)
            echo "Usage: bash $0"
            echo "Train FAI-OPSD with each problem's own solution (FAI_LAMBDA defaults to 1.0)."
            echo "Training seed: 42. Evaluation decoding seed: 42. FAI stats are on by default."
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
RUN_STAMP="$(date +%Y%m%d_%H%M%S)_$$"
export HF_HOME="${BASE_DIR}/.cache/huggingface"

# Four-GPU OPSD training: 8 examples x 4 GPUs x 1 accumulation = batch 32.
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NUM_PROCESSES=4
export PER_DEVICE_BATCH_4B=8
export GRADIENT_ACCUMULATION_4B=1
export EVAL_TENSOR_PARALLEL_SIZE=2
export VLLM_GPU_MEMORY_UTILIZATION=0.6
export GPU_MEMORY_UTILIZATION=0.9
export MAIN_PROCESS_PORT=auto
export FAI_LOG_STATS="${FAI_LOG_STATS:-1}"
EVAL_BENCHMARKS=(aime25 aime26 hmmt25)
TRAIN_SEEDS=(42)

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

# Use decoding seed 42 for evaluation.
export EVAL_SEED=42
export EVAL_VAL_N=12
export OVERWRITE_EVAL=0

# Partition checkpoint steps, not benchmarks. Each worker evaluates all datasets
# for its own checkpoints and writes to distinct raw-result paths.
source "${PROJECT_ROOT}/experiment_settings.env"
read -r -a eval_steps <<< "${OPSD_EVAL_STEPS}"
steps_01=()
steps_23=()
for i in "${!eval_steps[@]}"; do
    if (( i % 2 == 0 )); then
        steps_01+=("${eval_steps[i]}")
    else
        steps_23+=("${eval_steps[i]}")
    fi
done

run_eval_shard() {
    local devices="$1"
    local steps="$2"
    [[ -n "${steps}" ]] || return 0
    echo "Eval GPUs ${devices}: checkpoint steps ${steps}"
    CUDA_VISIBLE_DEVICES="${devices}" OPSD_EVAL_STEPS="${steps}" \
        EVAL_DATASETS="${EVAL_BENCHMARKS[*]}" EVAL_SKIP_SUMMARY=1 \
        bash "${PROJECT_ROOT}/eval/run_eval_matrix.sh" 4b opsd
}

set_run_paths() {
    local train_seed="$1"
    local run_tag="fai_opsd_qwen3_4b_4gpu_train_seed${train_seed}_${RUN_STAMP}"
    export OUTPUT_ROOT="${BASE_DIR}/outputs/${run_tag}"
    export RESULTS_ROOT="${BASE_DIR}/results/eval_seed${EVAL_SEED}/${run_tag}"
}

for train_seed in "${TRAIN_SEEDS[@]}"; do
    export SEED="${train_seed}"
    set_run_paths "${train_seed}"

    echo "FAI-OPSD; train seed: ${SEED}; lambda: ${FAI_LAMBDA:-1.0}"
    echo "Training output: ${OUTPUT_ROOT}"
    bash "${PROJECT_ROOT}/scripts/run_training.sh" opsd 4b
done

echo "All training runs finished; starting evaluation."
for train_seed in "${TRAIN_SEEDS[@]}"; do
    set_run_paths "${train_seed}"
    echo "Evaluating train seed ${train_seed} with decoding seed ${EVAL_SEED}"
    echo "Evaluation results: ${RESULTS_ROOT}"

    run_eval_shard "0,1" "${steps_01[*]}" &
    eval_pid_01=$!
    run_eval_shard "2,3" "${steps_23[*]}" &
    eval_pid_23=$!

    eval_failed=0
    wait "${eval_pid_01}" || { echo "Eval failed on GPUs 0,1 (train seed ${train_seed})" >&2; eval_failed=1; }
    wait "${eval_pid_23}" || { echo "Eval failed on GPUs 2,3 (train seed ${train_seed})" >&2; eval_failed=1; }
    if (( eval_failed )); then
        exit 1
    fi

    python "${PROJECT_ROOT}/eval/summarize_results.py" \
        --results_root "${RESULTS_ROOT}/raw" \
        --output_dir "${RESULTS_ROOT}"
done
