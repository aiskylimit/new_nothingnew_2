#!/usr/bin/env bash
set -e
source /mnt/local/uvenvs/mrl-text/bin/activate
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Downloaded folders: bert-base-uncased, bge-m3, gte-Qwen2-1.5B-instruct.
# Set MRL_MODELS_DIR when models are stored outside this project.
MODEL_NAME="${MODEL_NAME:-${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased}"
CUDA_DEVICE="${CUDA_DEVICE:-6}"
EPOCHS=2
BATCH_SIZE=64
LR=2e-5
TEMPERATURE=0.05
SEED=42
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
FLAG_MIN_LR="${FLAG_MIN_LR:-1.5e-5}"
FLAG_POOLING="${FLAG_POOLING:-mean}"

declare -A TRAIN_DIRS=(
    [mrl]=MRL [mipic]=MIPIC [flag_mrl]=FlagMRL [ese]=ESE [spec_mrl]=SpecMRL
)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

for METHOD in mrl flag_mrl spec_mrl ese mipic; do
    EXTRA_ARGS=()
    SCHEDULER_TAG="cosine"
    POOLING="mean"
    if [[ "$METHOD" == flag_mrl ]]; then
        POOLING="$FLAG_POOLING"
        EXTRA_ARGS=(--flag_lr 0.03 --lr_scheduler_type cosine_with_min_lr --min_lr "$FLAG_MIN_LR")
        SCHEDULER_TAG="cosine_with_min_lr_min${FLAG_MIN_LR}"
    fi
    OUTPUT_DIR="checkpoints/$METHOD/${MODEL_NAME##*/}/bs${BATCH_SIZE}_lr${LR}_t${TEMPERATURE}_ep${EPOCHS}_s${SEED}_pool${POOLING}_wr${WARMUP_RATIO}_${SCHEDULER_TAG}"
    echo "Running $METHOD -> $OUTPUT_DIR"

    "${PYTHON_BIN:-python}" -u "${TRAIN_DIRS[$METHOD]}/train.py" \
        --model_name "$MODEL_NAME" --output_dir "$OUTPUT_DIR" \
        --device cuda:0 \
        --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --lr "$LR" \
        --seed "$SEED" --temperature "$TEMPERATURE" \
        --pooling "$POOLING" \
        --warmup_ratio "$WARMUP_RATIO" \
        --eval_batch_size 512 \
        "${EXTRA_ARGS[@]}"
done
