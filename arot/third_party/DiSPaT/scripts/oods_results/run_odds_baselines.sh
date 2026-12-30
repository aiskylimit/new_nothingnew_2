#!/bin/bash
# Run baseline methods on all 30 ODDS datasets.
# Each dataset is processed sequentially; splits within a dataset run in parallel.
# Run from the DiSPaT/ project root.
set -e

n_splits=1
setting=semi_supervised
DATA_DIR="dataset"
EXP_BASE_DIR="exp"

ODDS_DATASETS=(
    "wine" "breastw" "cardio" "ecoli" "lymphography" "vertebral" "wbc" "yeast"
    "heart" "glass" "ionosphere" "letter_recognition" "mammography"
    "pendigits" "pima" "satellite" "satimage-2" "thyroid" "vowels" "shuttle"
    "seismic" "optdigits" "annthyroid"
    "http" "smtp" "mulcross" "covertype" "musk" "arrhythmia" "speech"
)

echo "Running baselines on ${#ODDS_DATASETS[@]} ODDS datasets (n_splits=${n_splits})"

for dataset in "${ODDS_DATASETS[@]}"; do
    echo ""
    echo "=========================================="
    echo "Dataset: $dataset"
    echo "=========================================="

    for ((split_idx = 0; split_idx < n_splits; split_idx++)); do
        python evaluate_baselines.py \
            --dataset "$dataset" \
            --data_dir "$DATA_DIR" \
            --n_splits "$n_splits" \
            --split_idx "$split_idx" \
            --normalize \
            --setting "$setting" &
    done
    wait

    expdir="$EXP_BASE_DIR/$dataset/$setting/split$n_splits"
    python -u evaluate/get_results.py \
        --dataset "$dataset" \
        --data_dir "$DATA_DIR" \
        --n_splits "$n_splits" \
        --setting "$setting" \
        --exp_base_dir "$EXP_BASE_DIR" \
        | tee "$expdir/evaluate_baselines.log"
done

echo ""
echo "All baseline evaluations complete."
