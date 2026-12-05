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
FLAG_OBJECTIVE=prefix_log_trace_ratio
FLAG_POOLING="${FLAG_POOLING:-mean}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"

declare -A TRAIN_DIRS=(
    [flag_mrl]=FlagMRL [spec_mrl]=SpecMRL
)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

for METHOD in flag_mrl spec_mrl; do
    EXTRA_ARGS=()
    CHECKPOINT_ROOT="checkpoints/$METHOD"
    POOLING="mean"
    if [[ "$METHOD" == flag_mrl ]]; then
        POOLING="$FLAG_POOLING"
        EXTRA_ARGS=(--flag_objective "$FLAG_OBJECTIVE" --flag_lr 0.03)
        CHECKPOINT_ROOT="$CHECKPOINT_ROOT/$FLAG_OBJECTIVE"
    fi
    OUTPUT_DIR="$CHECKPOINT_ROOT/${MODEL_NAME##*/}/bs${BATCH_SIZE}_lr${LR}_t${TEMPERATURE}_ep${EPOCHS}_s${SEED}_pool${POOLING}_wr${WARMUP_RATIO}_cosine_${RUN_ID}"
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
