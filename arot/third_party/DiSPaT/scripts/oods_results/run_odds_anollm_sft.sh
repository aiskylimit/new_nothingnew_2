#!/bin/bash
# Train and evaluate the AnoLLM SFT model (without DiSPaT self-play) on all 30 ODDS datasets.
# The SFT model serves as the AnoLLM baseline in Table 1 of the paper.
# Run from the DiSPaT/ project root.
set -e

export VLLM_USE_FLASHINFER=0
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

n_splits=1
setting=semi_supervised
DATA_DIR="dataset"
EXP_BASE_DIR="exp"
DISPAT_EXP_BASE_DIR="exp_dispat"

TRAIN_GPUS="${TRAIN_GPUS:-0}"
INFERENCE_GPUS="${INFERENCE_GPUS:-0}"
n_permutations=21

MODEL="smol-360"
LR=5e-5

# Map MODEL -> suffix for run name (matches get_run_name in SFT/train_anollm.py)
case "$MODEL" in
    "smol")      MODEL_SUFFIX="smolLM" ;;
    "smol-360")  MODEL_SUFFIX="smolLM360" ;;
    "smol-1.7b") MODEL_SUFFIX="smolLM1.7B" ;;
    *)           MODEL_SUFFIX="$MODEL" ;;
esac
LR_TAG=$(python -c "print('{:.0e}'.format(float('$LR')))")

# Batch sizes per dataset (from AnoLLM paper exp2-odds)
declare -A BATCH_SIZES
for d in wine breastw cardio ecoli lymphography vertebral wbc yeast heart glass \
         ionosphere letter_recognition mammography pendigits pima satellite \
         satimage-2 thyroid vowels shuttle; do
    BATCH_SIZES[$d]=32
done
for d in seismic optdigits annthyroid; do
    BATCH_SIZES[$d]=16
done
for d in http smtp; do
    BATCH_SIZES[$d]=128
done
BATCH_SIZES[mulcross]=96
BATCH_SIZES[covertype]=48
BATCH_SIZES[musk]=8
for d in arrhythmia speech; do
    BATCH_SIZES[$d]=2
done

ODDS_DATASETS=(
    "wine" "breastw" "cardio" "ecoli" "lymphography" "vertebral" "wbc" "yeast"
    "heart" "glass" "ionosphere" "letter_recognition" "mammography"
    "pendigits" "pima" "satellite" "satimage-2" "thyroid" "vowels" "shuttle"
    "seismic" "optdigits" "annthyroid"
    "http" "smtp" "mulcross" "covertype" "musk" "arrhythmia" "speech"
)

echo "Training AnoLLM SFT on ${#ODDS_DATASETS[@]} ODDS datasets (n_splits=${n_splits})"

split_idx=0

for dataset in "${ODDS_DATASETS[@]}"; do
    BATCH_SIZE=${BATCH_SIZES[$dataset]:-32}
    EVAL_BATCH_SIZE=$((BATCH_SIZE * 2))

    sft_exp_dir="$EXP_BASE_DIR/$dataset/$setting/split${n_splits}/split${split_idx}"
    sft_run_name="anollm_lr${LR_TAG}_standard_${MODEL_SUFFIX}_test"
    sft_model_dir="$sft_exp_dir/models/$sft_run_name"

    echo ""
    echo "=========================================="
    echo "Dataset: $dataset  (batch_size=$BATCH_SIZE)"
    echo "=========================================="

    # --- SFT Training ---
    if [ ! -f "$sft_model_dir/config.json" ]; then
        echo "Training SFT..."
        CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python SFT/train_anollm.py \
            --dataset "$dataset" \
            --data_dir "$DATA_DIR" \
            --model "$MODEL" \
            --lr "$LR" \
            --binning standard \
            --n_splits "$n_splits" \
            --split_idx "$split_idx" \
            --setting "$setting" \
            --max_steps 2000 \
            --batch_size "$BATCH_SIZE"
    else
        echo "SFT model already exists at $sft_model_dir — skipping training."
    fi

    # --- SFT Evaluation (using evaluate_dispat.py with the SFT model) ---
    sft_dispat_exp_dir="$DISPAT_EXP_BASE_DIR/sft/$dataset/split${split_idx}"

    CUDA_VISIBLE_DEVICES=$INFERENCE_GPUS python DiSPaT/evaluate_dispat.py \
        --dataset "$dataset" \
        --data_dir "$DATA_DIR" \
        --exp_dir "$sft_dispat_exp_dir" \
        --model_dir "$sft_model_dir" \
        --model "$MODEL" \
        --binning standard \
        --n_splits "$n_splits" \
        --split_idx "$split_idx" \
        --setting "$setting" \
        --batch_size "$EVAL_BATCH_SIZE" \
        --n_permutations "$n_permutations"

    python -u evaluate/get_results.py \
        --exp_dir "$sft_dispat_exp_dir" \
        --dataset "$dataset" \
        --data_dir "$DATA_DIR" \
        --n_splits "$n_splits" \
        --setting "$setting" \
        | tee "$sft_dispat_exp_dir/evaluate_sft.log"
done

echo ""
echo "AnoLLM SFT evaluation complete for all ODDS datasets."
