#!/usr/bin/env bash
set -e

usage() {
    echo "Usage: bash $0 [--cat|--cat_last4|--cat_last8|--cat_full_layer|--fai_last4] [--cat-suppress] [--cat-utility-aware] [--model 1.7b|4b|8b] [training-output-dir]"
    echo "No argument: train FAI-OPSD Qwen3-4B (seed 42, lambda 5 by default), then evaluate."
    echo "Use --cat for CAT v2 transport (lambda 1 by default, training only)."
    echo "Use --cat_last4 to apply CAT v2 only in the teacher's final four layers (lambda 5 by default)."
    echo "Use --cat_last8 to apply CAT v2 only in the teacher's final eight layers (lambda 5 by default)."
    echo "Use --cat_full_layer for CAT v2 across the teacher (layer 1 initializes donors; lambda 5 by default)."
    echo "Use --cat-suppress (alias -cat-supress) to drop CAT donor mass without renormalizing. Pairs with CAT layer flags."
    echo "Use --cat-utility-aware to spend the CAT budget on donors in descending expected grounding gain."
    echo "Use --fai_last4 to apply FAI only in the teacher's final four layers (lambda 5 by default, training only)."
    echo "Pass the directory printed as 'Training output:' to evaluate an existing run only."
    echo "Training and each evaluation use GPUs 2,3."
}

export CAT=0
export CAT_LAST4=0
export CAT_LAST8=0
export CAT_FULL_LAYER=0
export CAT_SUPPRESS=0
export CAT_UTILITY_AWARE=0
export FAI_LAST4="${FAI_LAST4:-0}"
model_size=""
existing_run=""
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --cat) export CAT=1 ;;
        --cat_last4) export CAT=1 CAT_LAST4=1 ;;
        --cat_last8) export CAT=1 CAT_LAST8=1 ;;
        --cat_full_layer) export CAT=1 CAT_FULL_LAYER=1 ;;
        --cat-suppress|--cat_suppress|-cat-supress) export CAT=1 CAT_SUPPRESS=1 ;;
        --cat-utility-aware|--cat_utility_aware) export CAT=1 CAT_UTILITY_AWARE=1 ;;
        --fai_last4) export FAI_LAST4=1 ;;
        --model)
            case "${2:-}" in
                1.7b|4b|8b) model_size="$2"; shift ;;
                *) echo "--model requires 1.7b, 4b, or 8b." >&2; exit 2 ;;
            esac
            ;;
        -*) usage >&2; exit 2 ;;
        *)
            if [[ -n "${existing_run}" ]]; then usage >&2; exit 2; fi
            existing_run="$1"
            ;;
    esac
    shift
done
if (( CAT_LAST4 + CAT_LAST8 + CAT_FULL_LAYER > 1 )); then
    echo "Choose only one of --cat_last4, --cat_last8 and --cat_full_layer." >&2
    exit 2
fi
if [[ "${CAT}" == 1 && "${FAI_LAST4}" == 1 ]]; then
    echo "CAT and --fai_last4 (or FAI_LAST4=1) cannot be used together." >&2
    exit 2
fi
if [[ -n "${existing_run}" ]]; then
    if [[ "${CAT}" == 1 ]]; then
        echo "--cat applies to training only; omit it when evaluating a saved run." >&2
        exit 2
    fi
    if [[ "${FAI_LAST4}" == 1 ]]; then
        echo "--fai_last4 applies to training only; omit it when evaluating a saved run." >&2
        exit 2
    fi
    if [[ -z "${model_size}" ]]; then
        for candidate in 1.7b 4b 8b; do
            if [[ -d "${existing_run}/opsd/opsd_qwen3_${candidate}_paper" ]]; then
                model_size="${candidate}"
                break
            fi
        done
        model_size="${model_size:-4b}"
    fi
    if [[ ! -d "${existing_run}/opsd/opsd_qwen3_${model_size}_paper" ]]; then
        echo "Expected ${existing_run}/opsd/opsd_qwen3_${model_size}_paper." >&2
        exit 2
    fi
fi
model_size="${model_size:-4b}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /mnt/local/uvenvs/fai/bin/activate

# Must match the destinations in download.txt.
PROJECT_NAME="aiskylimit_new_nothingnew_2"
BASE_DIR="/mnt/local/${PROJECT_NAME}/OPSD"
export MODEL_ROOT="${BASE_DIR}/models"
export PREPARED_DATA_ROOT="${BASE_DIR}/data/processed"
export HF_HOME="${BASE_DIR}/.cache/huggingface"

export CUDA_VISIBLE_DEVICES="2,3"
export EVAL_TENSOR_PARALLEL_SIZE=2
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

if [[ -z "${existing_run}" ]]; then
    export SEED=42
    export NUM_PROCESSES=2
    export PER_DEVICE_BATCH_4B=8
    export GRADIENT_ACCUMULATION_4B=2
    export FAI_LOG_STATS="${FAI_LOG_STATS:-1}"
    RUN_STAMP="$(date +%Y%m%d_%H%M%S)_$$"
    method_tag=fai
    default_lambda=5.0
    if [[ "${CAT}" == 1 ]]; then method_tag=cat_v2; default_lambda=1.0; fi
    if [[ "${CAT_LAST4}" == 1 ]]; then method_tag=cat_v2_last4; default_lambda=5.0; fi
    if [[ "${CAT_LAST8}" == 1 ]]; then method_tag=cat_v2_last8; default_lambda=5.0; fi
    if [[ "${CAT_FULL_LAYER}" == 1 ]]; then method_tag=cat_v2_full_layer; default_lambda=5.0; fi
    if [[ "${CAT_UTILITY_AWARE}" == 1 ]]; then method_tag="${method_tag}_utility_aware"; fi
    if [[ "${CAT_SUPPRESS}" == 1 ]]; then method_tag="${method_tag}_suppress"; fi
    if [[ "${FAI_LAST4}" == 1 ]]; then method_tag=fai_last4; fi
    export FAI_LAMBDA="${FAI_LAMBDA:-${default_lambda}}"
    export OUTPUT_ROOT="${BASE_DIR}/outputs/${method_tag}_opsd_qwen3_${model_size}_2gpu_train_seed${SEED}_lambda${FAI_LAMBDA}_${RUN_STAMP}"
    if [[ ! -d "${PREPARED_DATA_ROOT}/train" ]]; then
        python "${PROJECT_ROOT}/data/prepare_data.py" \
            --raw_root "${BASE_DIR}/data/raw" \
            --output_root "${PREPARED_DATA_ROOT}" \
            --only_train
    fi
    echo "Training output: ${OUTPUT_ROOT}"
    bash "${PROJECT_ROOT}/scripts/run_training.sh" opsd "${model_size}"
else
    OUTPUT_ROOT="$(cd "${existing_run}" && pwd)"
    export OUTPUT_ROOT
fi

export RESULTS_ROOT="${BASE_DIR}/results/eval_seed${EVAL_SEED}/$(basename "${OUTPUT_ROOT}")"

echo "Checkpoint output: ${OUTPUT_ROOT}"
echo "Evaluation results: ${RESULTS_ROOT}"
EVAL_DATASETS="${EVAL_BENCHMARKS[*]}" EVAL_SKIP_SUMMARY=0 \
    bash "${PROJECT_ROOT}/eval/run_eval_matrix.sh" "${model_size}" opsd
