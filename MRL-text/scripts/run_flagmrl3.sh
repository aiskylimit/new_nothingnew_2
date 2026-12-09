#!/usr/bin/env bash
set -euo pipefail

if [[ -f /mnt/local/uvenvs/mrl-text/bin/activate ]]; then
    source /mnt/local/uvenvs/mrl-text/bin/activate
elif [[ -f "$HOME/.venvs/ml-global/bin/activate" ]]; then
    source "$HOME/.venvs/ml-global/bin/activate"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CUDA_DEVICE="${CUDA_DEVICE:-6}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

# Usage examples:
#   bash scripts/run_flagmrl3.sh
#   MODEL_NAME="$PWD/models/bge-m3" bash scripts/run_flagmrl3.sh
#   LAMBDA_AUSD_VALUES="0.0 0.1 1.0" bash scripts/run_flagmrl3.sh
#   U_INIT=dct LAMBDA_AUSD_VALUES="0.0" bash scripts/run_flagmrl3.sh

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
PRECISION="${PRECISION:-auto}"
EPOCHS="${EPOCHS:-2}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-2e-5}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-cosine}"
MIN_LR="${MIN_LR:-0.0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LENGTH="${MAX_LENGTH:-256}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
TEMPERATURE="${TEMPERATURE:-0.05}"
POOLING="${POOLING:-mean}"
BASIS_EPS="${BASIS_EPS:-1e-8}"

# Flag-Manifold Riemannian optimization: L_flag(U) = L_NCE(U) + lambda_ausd * L_AUSD(U)
U_INIT="${U_INIT:-contrastive}"
U_SCHEDULER="${U_SCHEDULER:-coupled}"
BASIS_INIT_PAIRS="${BASIS_INIT_PAIRS:-5000}"
BASIS_WARMUP_STEPS="${BASIS_WARMUP_STEPS:-500}"
RETRACTION="${RETRACTION:-newton_schulz}"
LR_U_VALUES="${LR_U_VALUES:-0.02}"
LAMBDA_AUSD_VALUES="${LAMBDA_AUSD_VALUES:-0.0}"

NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_EVERY="${LOG_EVERY:-10}"
SEED="${SEED:-42}"
DATA_PATH="${DATA_PATH:-$PWD/data/quora-duplicates-pair.csv}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-150000}"
MODEL_NAME="${MODEL_NAME:-${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased}"

EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-256}"
RUN_EVAL="${RUN_EVAL:-1}"

TRAIN_ARGS=(
    --model_name "$MODEL_NAME"
    --pooling "$POOLING"
    --data_path "$DATA_PATH"
    --max_train_samples "$MAX_TRAIN_SAMPLES"
    --device "$DEVICE"
    --precision "$PRECISION"
    --epochs "$EPOCHS"
    --batch_size "$BATCH_SIZE"
    --lr "$LR"
    --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --min_lr "$MIN_LR"
    --weight_decay "$WEIGHT_DECAY"
    --warmup_ratio "$WARMUP_RATIO"
    --max_length "$MAX_LENGTH"
    --max_grad_norm "$MAX_GRAD_NORM"
    --temperature "$TEMPERATURE"
    --u_init "$U_INIT"
    --u_scheduler "$U_SCHEDULER"
    --basis_init_pairs "$BASIS_INIT_PAIRS"
    --basis_warmup_steps "$BASIS_WARMUP_STEPS"
    --retraction "$RETRACTION"
    --basis_eps "$BASIS_EPS"
    --num_workers "$NUM_WORKERS"
    --log_every "$LOG_EVERY"
    --seed "$SEED"
    --run_eval "$RUN_EVAL"
    --eval_batch_size "$EVAL_BATCH_SIZE"
    --eval_max_length "$EVAL_MAX_LENGTH"
    --eval_splits test
    --eval_languages eng
)
if [[ -n "${WARMUP_STEPS:-}" ]]; then TRAIN_ARGS+=(--warmup_steps "$WARMUP_STEPS"); fi

SCHEDULER_TAG="$LR_SCHEDULER_TYPE"
if [[ "$LR_SCHEDULER_TYPE" == cosine_with_min_lr ]]; then
    SCHEDULER_TAG="${SCHEDULER_TAG}_min${MIN_LR}"
fi

for LR_U in $LR_U_VALUES; do
    for LAMBDA_AUSD in $LAMBDA_AUSD_VALUES; do
        LRU_TAG="${LR_U//./p}"
        LAM_TAG="${LAMBDA_AUSD//./p}"
        OUTPUT_DIR="checkpoints/flag_mrl_3/${MODEL_NAME##*/}/bs${BATCH_SIZE}_lr${LR}_t${TEMPERATURE}_ep${EPOCHS}_s${SEED}_init${U_INIT}_lru${LRU_TAG}_lam${LAM_TAG}_usch${U_SCHEDULER}_pool${POOLING}_wr${WARMUP_RATIO}_${SCHEDULER_TAG}"

        echo "================================================"
        echo "FlagMRL-3 | model=$MODEL_NAME | u_init=$U_INIT | lr_u=$LR_U ($U_SCHEDULER) | lambda_ausd=$LAMBDA_AUSD"
        echo "Output: $OUTPUT_DIR"
        echo "================================================"

        "$PYTHON_BIN" -u FlagMRL3/train.py \
            "${TRAIN_ARGS[@]}" \
            --output_dir "$OUTPUT_DIR" \
            --lr_u "$LR_U" \
            --lambda_ausd "$LAMBDA_AUSD"
    done
done
