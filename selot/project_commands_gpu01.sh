#!/usr/bin/env bash
# SELOT (Selective Optimal Transport) — Standalone Extra Run (m=96 on Llama-3.1-8B) on GPU 0 (B200 180 GB).
# Completely independent of the original GPU 6 job (project_commands.sh): zero shared RUN_IDs, zero overlap.
# 100% offline: loads models and datasets strictly from /mnt/local, zero outbound uploads/pushes.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
export PYTHONPATH=.

VENV_PATH="/mnt/local/uvenvs/selot"
if [ ! -f "${VENV_PATH}/bin/activate" ]; then
  echo "ERROR: ${VENV_PATH} does not exist. Build env first with: #i selot.txt" >&2
  exit 1
fi
source "${VENV_PATH}/bin/activate"

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
BASE_DIR="/mnt/local/${PROJECT_NAME}/selot"
MODELS_DIR="${BASE_DIR}/models"
RAW_SRC="${BASE_DIR}/raw_src"
WORK="${BASE_DIR}/work_v3"
RESULTS_ROOT="${BASE_DIR}/results_v3"

GPU_IDS="${GPU_IDS:-0}"
TMP_GPU="${BASE_DIR}/tmp_g${GPU_IDS}"
VLLM_GPU="${BASE_DIR}/.cache/vllm_g${GPU_IDS}"
mkdir -p "${WORK}" "${RESULTS_ROOT}" "${TMP_GPU}" "${VLLM_GPU}" "${BASE_DIR}/.cache/huggingface"

export HF_HOME="${BASE_DIR}/.cache/huggingface"
export TMPDIR="${TMP_GPU}"
export VLLM_CACHE_ROOT="${VLLM_GPU}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SELOT_EMB_MODEL="${MODELS_DIR}/all-MiniLM-L6-v2"
export SELOT_ALPHASTEER_DIR="${RAW_SRC}/AlphaLab-USTC__AlphaSteer"

# B200 180 GB throughput settings
export VENV="${VENV_PATH}"
export WORK RESULTS_ROOT MODELS_DIR
export ALLOW_VERSION_MISMATCH=1 MIN_FREE_MB=40000
export JUDGE_EXTRA="[]" STRONGREJECT=0 ALPACA=1 OVERREFUSAL=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SELOT_GEN_BATCH="${SELOT_GEN_BATCH:-128}"
export SELOT_GEN_BATCH_MAX="${SELOT_GEN_BATCH_MAX:-256}"
export SELOT_GEN_MEM_TARGET="${SELOT_GEN_MEM_TARGET:-0.85}"
export SELOT_VLLM_MAX_SEQS="${SELOT_VLLM_MAX_SEQS:-64}"

MASTER_LOG="${RESULTS_ROOT}/selot_m96_gpu${GPU_IDS}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT OFFLINE B200 EXTRA RUN (m=96) | GPU_IDS=${GPU_IDS} | BASE_DIR=${BASE_DIR}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

LLAMA_CFG="configs/data/v3_no_llm_adaptive.yaml"
RUN_ID="selot5_llama_L12_k2_m96_b100_a0.6"

# Reuse cached label + extract activations from GPU 6 (read-only on shared acts/behavior)
STAGES="label,extract,fit,generate,judge,summary"
if [ -f "${WORK}/acts/llama3.1-8b/layers.json" ]; then
  STAGES="fit,generate,judge,summary"
fi

echo ""
echo ">>> [$(date '+%F %T')] STARTING RUN: ${RUN_ID} (llama3.1-8b, GPU ${GPU_IDS}, stages=${STAGES}) <<<"
GPU_IDS="${GPU_IDS}" STAGES="${STAGES}" \
  RUN_ID="${RUN_ID}" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${LLAMA_CFG}" \
  EXTRA_SETS="model.layers=[12] method.k=2 method.m=96 method.beta=100 method.target=split steer.alphas=[0.6] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
  bash run_stages.sh

# Print aggregated summary table of all completed runs directly to console
python scripts/summarize_all.py --results-root "${RESULTS_ROOT}" --out "${RESULTS_ROOT}/results_summary_all.md"
echo "=== [$(date '+%F %T')] EXTRA RUN m=96 COMPLETED ==="
