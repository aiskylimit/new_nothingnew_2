#!/bin/bash
# Full DiSPaT pipeline on all 30 ODDS datasets.
# For each dataset: (1) SFT training if needed, (2) DiSPaT self-play iterations,
# (3) evaluation, (4) result aggregation.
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
MAX_STEPS=2000
BETA=0.1
EPSILON=0.02
MAX_ITERATIONS=3
F_DIVERGENCE="kl"
GPU_MEMORY_UTILIZATION=0.7

case "$MODEL" in
    "smol")      MODEL_SUFFIX="smolLM" ;;
    "smol-360")  MODEL_SUFFIX="smolLM360" ;;
    "smol-1.7b") MODEL_SUFFIX="smolLM1.7B" ;;
    *)           MODEL_SUFFIX="$MODEL" ;;
esac
LR_TAG=$(python -c "print('{:.0e}'.format(float('$LR')))")
RUN_PREFIX="anollm_lr${LR_TAG}_standard_${MODEL_SUFFIX}"

# ---------- batch size mapping (from AnoLLM paper exp2-odds) ----------
declare -A BATCH_SIZES
for d in wine breastw cardio ecoli lymphography vertebral wbc yeast heart glass \
         ionosphere letter_recognition mammography pendigits pima satellite \
         satimage-2 thyroid vowels shuttle; do
    BATCH_SIZES[$d]=32
done
for d in seismic optdigits annthyroid; do BATCH_SIZES[$d]=16; done
for d in http smtp;                    do BATCH_SIZES[$d]=128; done
BATCH_SIZES[mulcross]=96
BATCH_SIZES[covertype]=48
BATCH_SIZES[musk]=8
for d in arrhythmia speech;            do BATCH_SIZES[$d]=2; done

ODDS_DATASETS=(
    "wine" "breastw" "cardio" "ecoli" "lymphography" "vertebral" "wbc" "yeast"
    "heart" "glass" "ionosphere" "letter_recognition" "mammography"
    "pendigits" "pima" "satellite" "satimage-2" "thyroid" "vowels" "shuttle"
    "seismic" "optdigits" "annthyroid"
    "http" "smtp" "mulcross" "covertype" "musk" "arrhythmia" "speech"
)

split_idx=0

echo "Running DiSPaT on ${#ODDS_DATASETS[@]} ODDS datasets (n_splits=${n_splits})"

for dataset in "${ODDS_DATASETS[@]}"; do
    BATCH_SIZE=${BATCH_SIZES[$dataset]:-32}
    EVAL_BATCH_SIZE=$((BATCH_SIZE * 2))

    echo ""
    echo "=========================================="
    echo "Dataset: $dataset  (batch_size=$BATCH_SIZE)"
    echo "=========================================="

    sft_exp_dir="$EXP_BASE_DIR/$dataset/$setting/split${n_splits}/split${split_idx}"
    sft_model_dir="$sft_exp_dir/models"

    # --- 0. SFT Training (if not already done) ---
    sft_run_name="anollm_lr${LR_TAG}_standard_${MODEL_SUFFIX}_test"
    finetuned_model="$sft_model_dir/$sft_run_name"

    if [ ! -f "$finetuned_model/config.json" ]; then
        echo "Training SFT model for $dataset..."
        CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python SFT/train_anollm.py \
            --dataset "$dataset" \
            --data_dir "$DATA_DIR" \
            --model "$MODEL" \
            --lr "$LR" \
            --binning standard \
            --n_splits "$n_splits" \
            --split_idx "$split_idx" \
            --setting "$setting" \
            --max_steps "$MAX_STEPS" \
            --batch_size "$BATCH_SIZE"
    else
        echo "SFT model already exists — skipping training."
    fi

    if [ ! -f "$finetuned_model/config.json" ]; then
        echo "ERROR: SFT model not found at $finetuned_model. Skipping $dataset."
        continue
    fi

    # --- DiSPaT data and experiment directories ---
    iter0_run_name="${RUN_PREFIX}_iter0_steps${MAX_STEPS}_eps${EPSILON}_beta${BETA}_f${F_DIVERGENCE}_spin"
    dispat_data_dir="dispat_data/$dataset/split${split_idx}/${iter0_run_name}"
    dispat_exp_dir="$DISPAT_EXP_BASE_DIR/360M/$dataset/split${split_idx}"

    # --- 1. Iteration 0: generate + train ---
    echo "Iteration 0: Generating samples..."
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python DiSPaT/generate_dispat_samples_vllm.py \
        --dataset "$dataset" \
        --setting "$setting" \
        --data_dir "$DATA_DIR" \
        --base_model_dir "$finetuned_model" \
        --model "$MODEL" \
        --binning standard \
        --n_splits "$n_splits" \
        --split_idx "$split_idx" \
        --output_dir "$dispat_data_dir" \
        --iteration 0 \
        --n_target_features 4 \
        --use_normal_generation \
        --generation_temperature 1.0 \
        --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION"

    echo "Iteration 0: Training DiSPaT..."
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python DiSPaT/train_dispat.py \
        --dataset "$dataset" \
        --setting "$setting" \
        --data_dir "$DATA_DIR" \
        --reference_model_dir "$finetuned_model" \
        --spin_data_dir "$dispat_data_dir" \
        --exp_dir "$dispat_exp_dir" \
        --model "$MODEL" \
        --lr "$LR" \
        --binning standard \
        --n_splits "$n_splits" \
        --split_idx "$split_idx" \
        --beta "$BETA" \
        --epsilon "$EPSILON" \
        --f_divergence_type "$F_DIVERGENCE" \
        --max_steps "$MAX_STEPS" \
        --batch_size "$BATCH_SIZE" \
        --eval_n_permutations "$n_permutations" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --iteration 0

    # --- 2. Iterations 1 .. MAX_ITERATIONS ---
    for ITER in $(seq 1 $MAX_ITERATIONS); do
        PREV_ITER=$((ITER - 1))
        prev_run_name="${RUN_PREFIX}_iter${PREV_ITER}_steps${MAX_STEPS}_eps${EPSILON}_beta${BETA}_f${F_DIVERGENCE}_spin"
        prev_model_dir="$dispat_exp_dir/models/$prev_run_name"

        if [ ! -f "$prev_model_dir/config.json" ]; then
            echo "ERROR: iteration $PREV_ITER model not found — stopping at iteration $ITER."
            break
        fi

        echo "Iteration $ITER: Generating samples..."
        CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python DiSPaT/generate_dispat_samples_vllm.py \
            --dataset "$dataset" \
            --setting "$setting" \
            --data_dir "$DATA_DIR" \
            --base_model_dir "$prev_model_dir" \
            --model "$MODEL" \
            --binning standard \
            --n_splits "$n_splits" \
            --split_idx "$split_idx" \
            --output_dir "$dispat_data_dir" \
            --iteration "$ITER" \
            --n_target_features 4 \
            --use_normal_generation \
            --generation_temperature 1.0 \
            --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION"

        echo "Iteration $ITER: Training DiSPaT..."
        CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python DiSPaT/train_dispat.py \
            --dataset "$dataset" \
            --setting "$setting" \
            --data_dir "$DATA_DIR" \
            --reference_model_dir "$prev_model_dir" \
            --spin_data_dir "$dispat_data_dir" \
            --exp_dir "$dispat_exp_dir" \
            --model "$MODEL" \
            --lr "$LR" \
            --binning standard \
            --n_splits "$n_splits" \
            --split_idx "$split_idx" \
            --beta "$BETA" \
            --epsilon "$EPSILON" \
            --f_divergence_type "$F_DIVERGENCE" \
            --max_steps "$MAX_STEPS" \
            --batch_size "$BATCH_SIZE" \
            --eval_n_permutations "$n_permutations" \
            --eval_batch_size "$EVAL_BATCH_SIZE" \
            --iteration "$ITER"
    done

    # --- 3. Final evaluation ---
    final_run_name="${RUN_PREFIX}_iter${MAX_ITERATIONS}_steps${MAX_STEPS}_eps${EPSILON}_beta${BETA}_f${F_DIVERGENCE}_spin"
    final_model_dir="$dispat_exp_dir/models/$final_run_name"

    if [ ! -f "$final_model_dir/config.json" ]; then
        echo "WARNING: Final DiSPaT model not found at $final_model_dir — skipping evaluation."
        continue
    fi

    echo "Evaluating final DiSPaT model..."
    CUDA_VISIBLE_DEVICES=$INFERENCE_GPUS python DiSPaT/evaluate_dispat.py \
        --dataset "$dataset" \
        --data_dir "$DATA_DIR" \
        --exp_dir "$dispat_exp_dir" \
        --model_dir "$final_model_dir" \
        --model "$MODEL" \
        --binning standard \
        --n_splits "$n_splits" \
        --split_idx "$split_idx" \
        --setting "$setting" \
        --batch_size "$EVAL_BATCH_SIZE" \
        --n_permutations "$n_permutations"

    python -u evaluate/get_results.py \
        --exp_dir "$dispat_exp_dir" \
        --dataset "$dataset" \
        --data_dir "$DATA_DIR" \
        --n_splits "$n_splits" \
        --setting "$setting" \
        | tee "$dispat_exp_dir/evaluate_dispat.log"

    echo "DiSPaT done for $dataset."
done

echo ""
echo "All ODDS DiSPaT experiments complete."
