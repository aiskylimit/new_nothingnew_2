#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased" bash ./scripts/run_flagmrl2.sh
CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bge-m3" bash ./scripts/run_flagmrl2.sh
CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bert-base-uncased" bash ./scripts/command.sh
CUDA_DEVICE=6 MODEL_NAME="${MRL_MODELS_DIR:-$PWD/models}/bge-m3" bash ./scripts/command.sh
