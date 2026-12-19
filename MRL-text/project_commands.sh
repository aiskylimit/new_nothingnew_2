#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased" bash ./scripts/run_flagmrl3.sh
CUDA_DEVICE=0 MODEL=bert  bash scripts/run_main_experiments.sh
CUDA_DEVICE=1 MODEL=bgem3 bash scripts/run_main_experiments.sh
CUDA_DEVICE=2 MODEL=qwen3 bash scripts/run_main_experiments.sh