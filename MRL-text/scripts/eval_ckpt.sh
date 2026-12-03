#!/usr/bin/env bash

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

source /mnt/local/uvenvs/mrl-text/bin/activate
# checkpoints/mrl/bge-m3/bs64_lr2e-5_t0.05_ep2_s42
CKPT_PATH="/mnt/local/aiskylimit_new_nothingnew_2/MRL-text/checkpoints/mrl/bert-base-uncased/bs64_lr2e-5_t0.05_ep2_s42"
MATRYOSHKA_DIMS=(16 32 64 128 256 512 768)
CUDA_DEVICE="6"
DEVICE="cuda"
PYTHON_BIN="python"
EVAL_BATCH_SIZE=512
EVAL_MAX_LENGTH=256
SEED=42
EVAL_DATA_DIR="$PWD/data/mteb"
OUTPUT_DIR="$CKPT_PATH/eval"
EVAL_SPLITS=(test)
EVAL_LANGUAGES=(eng)

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

"$PYTHON_BIN" -u FlagMRL/eval.py \
    --checkpoint_dir "$CKPT_PATH" \
    --matryoshka_dims "${MATRYOSHKA_DIMS[@]}" \
    --device "$DEVICE" \
    --eval_batch_size "$EVAL_BATCH_SIZE" \
    --eval_max_length "$EVAL_MAX_LENGTH" \
    --seed "$SEED" \
    --eval_data_dir "$EVAL_DATA_DIR" \
    --eval_splits "${EVAL_SPLITS[@]}" \
    --eval_languages "${EVAL_LANGUAGES[@]}" \
    --output_dir "$OUTPUT_DIR"
