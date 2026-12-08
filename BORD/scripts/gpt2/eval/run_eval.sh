#!/usr/bin/env bash
# Fair 5-benchmark x 5-seed GPT-2 evaluator (MiniLLM / AMiD / WASD protocol).
#
# Usage (from OS_VDKL root):
#   1) Legacy relative checkpoint under TRAIN_ROOT:
#        bash ./scripts/gpt2/eval/run_eval.sh <rel_ckpt_or_run>
#   2) Arbitrary checkpoint directory with explicit eval tag (for base / experts / merged / final):
#        MODEL_PATH_OVERRIDE=/abs/path/to/ckpt bash ./scripts/gpt2/eval/run_eval.sh <eval_tag>
#
# Fast multi-GPU vLLM path (default, EVAL_LEGACY=0):
#   - Uses ALL visible GPUs in CUDA_VISIBLE_DEVICES (e.g. 6,7 -> 2 DP workers).
#   - Auto-detects vLLM in current python or pre-installed vLLM venvs (OS_VDKL_EVAL_VENV / contra / opsd / grit / fai).
#   - Uses exact V1 NoRepeatNGramLogitsProcessor (ngram=6) & WASD official UnNI dev_num=10000.
#   - Falls back cleanly to fast multi-GPU pure-PyTorch HF generation if vLLM is unavailable.
#   - Resumable per (benchmark, seed) and outputs exact parse_result.py format.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

ckpt=${1:?"usage: bash ./scripts/gpt2/eval/run_eval.sh <checkpoint_or_eval_tag>"}
TRAIN_ROOT=${TRAIN_ROOT:-"results/gpt2/train"}
EVAL_SAVE_ROOT=${EVAL_SAVE_ROOT:-"results/gpt2/eval_main"}
DATA_ROOT=${DATA_ROOT:-"./data"}
EVAL_GPUS=${EVAL_GPUS:-1}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-128}
EVAL_BACKEND=${EVAL_BACKEND:-auto}
EVAL_LEGACY=${EVAL_LEGACY:-0}
UINST_DEV_NUM=${UINST_DEV_NUM:-10000}
EVAL_DTYPE=${EVAL_DTYPE:-float16}
EVAL_GPU_MEM_UTIL=${EVAL_GPU_MEM_UTIL:-0.60}
EVAL_MAX_NUM_SEQS=${EVAL_MAX_NUM_SEQS:-512}
EVAL_ROUGE_WORKERS=${EVAL_ROUGE_WORKERS:-8}
export TRAIN_ROOT EVAL_SAVE_ROOT DATA_ROOT EVAL_BATCH_SIZE

ckpt=${ckpt%/}

if [ -n "${MODEL_PATH_OVERRIDE:-}" ]; then
    model_dir="${MODEL_PATH_OVERRIDE%/}"
    if [ ! -d "${model_dir}" ]; then
        echo "checkpoint not found (MODEL_PATH_OVERRIDE): ${model_dir}" >&2
        exit 1
    fi
    export MODEL_PATH_OVERRIDE="${model_dir}"
else
    case "${ckpt}" in
        *"${TRAIN_ROOT}/"*) ckpt=${ckpt#*"${TRAIN_ROOT}/"} ;;
        *"results/gpt2/train/"*) ckpt=${ckpt#*"results/gpt2/train/"} ;;
    esac
    # A run directory (no config.json directly inside): pick step with best validation ROUGE-L
    if [ -d "${TRAIN_ROOT}/${ckpt}" ] && [ ! -f "${TRAIN_ROOT}/${ckpt}/config.json" ] && [[ ! "$(basename "${ckpt}")" =~ ^[0-9]+$ ]]; then
        step=$(python ./tools/find_best_ckpt.py "${TRAIN_ROOT}/${ckpt}") || exit 1
        ckpt="${ckpt}/${step}"
    fi
    model_dir="${TRAIN_ROOT}/${ckpt}"
    if [ ! -d "${model_dir}" ]; then
        echo "checkpoint not found: ${model_dir}" >&2
        exit 1
    fi
fi

# Pick a python binary that has vllm + transformers + safetensors when EVAL_BACKEND is auto/vllm.
# ROUGE-L scoring falls back automatically to the active os-vdkl python (--score-python) if the
# vLLM venv does not include rouge_score (e.g. /mnt/local/uvenvs/opsd or grit).
pick_eval_python() {
    local cand
    if [ "${EVAL_BACKEND}" != "hf" ]; then
        if python -c "import vllm, transformers, safetensors" >/dev/null 2>&1; then
            echo "python"
            return 0
        fi
        local candidates=()
        if [ -n "${OS_VDKL_EVAL_VENV:-}" ]; then
            candidates+=("${OS_VDKL_EVAL_VENV}/bin/python")
        fi
        candidates+=(
            "/mnt/local/uvenvs/contra/bin/python"
            "/mnt/local/uvenvs/opsd/bin/python"
            "/mnt/local/uvenvs/grit/bin/python"
            "/mnt/local/uvenvs/fai/bin/python"
            "/mnt/local/uvenvs/tropic/bin/python"
            "/mnt/local/uvenvs/cored/bin/python"
            "/mnt/local/uvenvs/palign/bin/python"
        )
        for cand in /mnt/local/uvenvs/*/bin/python; do
            [ -x "${cand}" ] && candidates+=("${cand}")
        done
        for cand in "${candidates[@]}"; do
            if [ -x "${cand}" ] && "${cand}" -c "import vllm, transformers, safetensors" >/dev/null 2>&1; then
                echo "${cand}"
                return 0
            fi
        done
    fi
    echo "python"
}

if [ "${EVAL_LEGACY}" != "1" ]; then
    SCORE_PY="$(command -v python)"
    EVAL_PY=$(pick_eval_python)
    echo "Evaluating ${model_dir} (tag=${ckpt}, backend=${EVAL_BACKEND}, python=${EVAL_PY}, score_py=${SCORE_PY}, gpus=${CUDA_VISIBLE_DEVICES:-auto}, uinst_dev_num=${UINST_DEV_NUM}) -> ${EVAL_SAVE_ROOT}"

    "${EVAL_PY}" ./tools/eval_gpt2_vllm.py \
        --model-path "${model_dir}" \
        --eval-tag "${ckpt}" \
        --data-root "${DATA_ROOT}" \
        --eval-save-root "${EVAL_SAVE_ROOT}" \
        --seeds "10,20,30,40,50" \
        --max-length 512 \
        --max-prompt-length 256 \
        --uinst-dev-num "${UINST_DEV_NUM}" \
        --temperature 1.0 \
        --top-p 1.0 \
        --top-k 0 \
        --no-repeat-ngram-size 6 \
        --backend "${EVAL_BACKEND}" \
        --dtype "${EVAL_DTYPE}" \
        --gpu-memory-utilization "${EVAL_GPU_MEM_UTIL}" \
        --max-num-seqs "${EVAL_MAX_NUM_SEQS}" \
        --hf-batch-size "${EVAL_BATCH_SIZE}" \
        --rouge-workers "${EVAL_ROUGE_WORKERS}" \
        --score-python "${SCORE_PY}"

    # Mean / std of ROUGE-L over the seeds -> ${EVAL_SAVE_ROOT}/_summary/
    python parse_result.py --model gpt2 --method "${ckpt}" --eval-dir "${EVAL_SAVE_ROOT}"
    exit 0
fi

# ---- Legacy DeepSpeed torchrun path (EVAL_LEGACY=1) ----
echo "Evaluating (LEGACY) ${model_dir} (tag=${ckpt}, gpus=${EVAL_GPUS}, bs=${EVAL_BATCH_SIZE}) -> ${EVAL_SAVE_ROOT}"

# Match arguments.py eval_main directory naming for resume checks
eval_rel_name=$(python -c '
import sys
parts = sys.argv[1].strip("/").split("/")
if parts[-1].isdigit():
    print("_".join(parts[:-1]) + "/" + parts[-1] if len(parts) > 1 else parts[-1])
else:
    print("_".join(parts))
' "${ckpt}")

run_bench() {
    local metric=$1 script=$2 seed=$3
    local log_path="${EVAL_SAVE_ROOT}/${metric}/${eval_rel_name}/${seed}/log.txt"
    if [ -f "${log_path}" ] && grep -q "'rougeL'" "${log_path}"; then
        echo "[eval] cached: ${metric} seed=${seed}"
        return 0
    fi
    # shellcheck disable=SC2086
    bash "./scripts/gpt2/eval/${script}" . 0 "${EVAL_GPUS}" "${ckpt}" \
        --seed "${seed}" --eval-batch-size "${EVAL_BATCH_SIZE}" ${EVAL_EXTRA_ARGS:-}
}

for seed in 10 20 30 40 50; do
    run_bench "dolly-512"     "eval_main_dolly.sh"     "${seed}"
    run_bench "self_inst-512" "eval_main_self_inst.sh" "${seed}"
    run_bench "vicuna-512"    "eval_main_vicuna.sh"    "${seed}"
    run_bench "sinst_11_-512" "eval_main_sinst.sh"     "${seed}"
    run_bench "uinst_11_-512" "eval_main_uinst.sh"     "${seed}"
done

# Mean / std of ROUGE-L over the seeds -> ${EVAL_SAVE_ROOT}/_summary/
python parse_result.py --model gpt2 --method "${ckpt}" --eval-dir "${EVAL_SAVE_ROOT}"
