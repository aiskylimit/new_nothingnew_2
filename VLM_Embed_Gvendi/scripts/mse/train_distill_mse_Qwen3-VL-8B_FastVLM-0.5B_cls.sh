#!/bin/bash

set -e

KD_WEIGHT=${1:-1.0}
PROJECTOR_LR=${2:-5e-4}

EXP_NAME="mse_kd-w${KD_WEIGHT}"
TEA_STU="Qwen3-VL-8B_FastVLM-0.5B-old_cls"

OUTPUT_DIR="training/${TEA_STU}_${EXP_NAME}"

echo "============================================================"
echo "Experiment:"
echo "  KD_LOSS_TYPE = mse_kd"
echo "  KD_WEIGHT    = $KD_WEIGHT"
echo "  PROJECTOR_LR = $PROJECTOR_LR"
echo ""
echo "OUTPUT_DIR:"
echo "  $OUTPUT_DIR"
echo "============================================================"


# ============================================================
# 1. TRAIN
# ============================================================

TRAIN_SCRIPT="train_distill_ddp.py"

torchrun --standalone --nproc_per_node=gpu $TRAIN_SCRIPT \
    --model_name "models/FastVLM-0.5B" \
    --teacher_model_name "models/Qwen3-VL-Embedding-8B" \
    --lora True \
    --teacher_lora False \
    --lora_r 64 \
    --lora_alpha 64 \
    --teacher_pooling "eos" \
    --teacher_backbone "qwen3_vl" \
    --model_backbone "llava_qwen2_old" \
    --pooling "eos" \
    --student_hidden_dim 896 \
    --teacher_hidden_dim 4096 \
    --dataset_name "vlm2vec_train/MMEB-train" \
    --subset_name "ImageNet_1K" "N24News" "HatefulMemes" "VOC2007" "SUN397" \
    --dataset_split "original" \
    --image_dir "vlm2vec_train/MMEB-train" \
    --percent_data 1.0 \
    --output_dir $OUTPUT_DIR \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --bf16 \
    --save_total_limit 5 \
    --logging_steps 1 \
    --save_strategy "epoch" \
    --seed 42 \
    --weight_decay 0.01 \
    --normalize True \
    --teacher_normalize True \
    --lr_scheduler_type "constant" \
    --warmup_ratio 0.05 \
    --kd_loss_type "mse_kd" \
    --kd_weight $KD_WEIGHT \
    --image_resolution "low" \
    --projector_config_path "config/projector_config_emo.json" \
    --projector_lr $PROJECTOR_LR


# ============================================================
# 2. CHECKPOINT
# ============================================================

MODEL="$OUTPUT_DIR/checkpoint-epoch-0"

if [ ! -d "$MODEL" ]; then
    echo "ERROR: Checkpoint not found:"
    echo "$MODEL"
    exit 1
fi

echo ""
echo "============================================================"
echo "Training finished."
echo "Checkpoint:"
echo "  $MODEL"
echo "============================================================"


# ============================================================
# 3. EVAL
# ============================================================

EVAL_SUBSETS=(
    "ImageNet-1K"
    "N24News"
    "HatefulMemes"
    "VOC2007"
    "SUN397"
    "Place365"
    "ImageNet-A"
    "ImageNet-R"
    "ObjectNet"
    "Country211"
)

EVAL_BATCH_SIZE=16
OUTPUT_BASE="./MMEB-eval_outputs/${TEA_STU}_${EXP_NAME}"

for BATCH_SIZE in \
    "$EVAL_BATCH_SIZE" \
    "$((EVAL_BATCH_SIZE - 1))" \
    "$((EVAL_BATCH_SIZE - 2))"
do
    if [ "$BATCH_SIZE" -lt 1 ]; then
        continue
    fi

    OUTPUT_PATH="${OUTPUT_BASE}_b${BATCH_SIZE}"

    echo "======================================"
    echo "Evaluating with batch size: $BATCH_SIZE"
    echo "Output: $OUTPUT_PATH"
    echo "======================================"

    rm -rf "$OUTPUT_PATH"

    python eval_mmeb.py \
        --model_name "$MODEL" \
        --encode_output_path "$OUTPUT_PATH" \
        --lora True \
        --lora_r 64 \
        --lora_alpha 64 \
        --pooling eos \
        --model_backbone llava_qwen2_old \
        --normalize True \
        --bf16 \
        --dataset_name vlm2vec_eval/MMEB-eval \
        --subset_name "${EVAL_SUBSETS[@]}" \
        --dataset_split test \
        --per_device_eval_batch_size "$BATCH_SIZE" \
        --image_dir eval_images/ \
        --tgt_prefix_mod \
        --load_pretrained_lora True \
        --report_to none

done

echo ""
echo "============================================================"
echo "DONE"
echo "Experiment:"
echo "  $EXP_NAME"
echo ""
echo "Train:"
echo "  $OUTPUT_DIR"
echo ""
echo "Eval:"
echo "  ${OUTPUT_BASE}_b*"
echo "============================================================"
