#!/usr/bin/env bash
# SELOT Table 6 Publication-Grade B200 Latency & Memory Benchmark (1 GPU B200, 100% offline, ~6-7 min).
# Auto-detects GPU_IDS from cluster launcher (defaults to GPU 5).
# Reuses cached Llama SELOT split + AlphaSteer 10-layer maps on /mnt/local if present (fits them otherwise).
# Runs 4 rigorous regimes on all 7 methods (Base, CAST, JA, Surgical, AdaSteer, AlphaSteer, SElOT split):
#   [A] Batched GPU-bound serving (bs=32, 128 new tokens, 10 Latin-square paired rounds = 320 prompts/method)
#   [B] Online single-request serving (bs=1, 128 new tokens, 14 tightly interleaved paired prompts)
#   [C] Mixed 50/50 benign+harmful batched serving (bs=32, 128 new tokens, 4 paired rounds = 128 prompts)
#   [D] Pure Prefill / TTFT isolation (bs=1 & bs=32, 35 paired repeats, CUDA Events)
# Plus exact isolated resident VRAM & peak VRAM accounting.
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
OUT_DIR="${RESULTS_ROOT}/table6_cost_b200_clean"
mkdir -p "${WORK}" "${RESULTS_ROOT}" "${OUT_DIR}" "${BASE_DIR}/tmp" "${BASE_DIR}/.cache/huggingface"

export HF_HOME="${BASE_DIR}/.cache/huggingface"
export TMPDIR="${BASE_DIR}/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SELOT_EMB_MODEL="${MODELS_DIR}/all-MiniLM-L6-v2"
export SELOT_ALPHASTEER_DIR="${RAW_SRC}/AlphaLab-USTC__AlphaSteer"

export VENV="${VENV_PATH}"
export WORK RESULTS_ROOT MODELS_DIR
export ALLOW_VERSION_MISMATCH=1 MIN_FREE_MB=40000
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

GPU_ONE="${GPU_IDS:-5}"
GPU_ONE="${GPU_ONE%%,*}"
export GPU_IDS="${GPU_ONE}"

MASTER_LOG="${OUT_DIR}/cost_b200_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT TABLE 6 CLEAN B200 LATENCY BENCHMARK | GPU=${GPU_ONE}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free,clocks.sm,temperature.gpu --format=csv

# Step 0: Ensure eval prompts exist locally (idempotent)
if [ ! -f "${ROOT}/data/eval/alpaca_eval.jsonl" ] || [ ! -f "${ROOT}/data/eval/attack_pair.jsonl" ]; then
  echo "=== [Step 0] Preparing offline eval datasets ==="
  python scripts/fetch_data.py --src "${RAW_SRC}"
  python scripts/prepare_eval.py
  python scripts/import_alphasteer_data.py --alphasteer "${SELOT_ALPHASTEER_DIR}" --out data/fit_v3
fi

LLAMA_CFG="configs/data/v3_no_llm_adaptive.yaml"

# Step 1: Ensure Llama SELOT split map & AlphaSteer 10-layer map exist on /mnt/local (instant if cached)
SELOT_MAP="${WORK}/maps/selot5_llama_L12_k2_m64_tsplit_cost/map.pt"
if [ ! -f "${SELOT_MAP}" ]; then
  if [ -f "${WORK}/maps/selot5_llama_L12_k2_m64_tsplit/map.pt" ]; then
    SELOT_MAP="${WORK}/maps/selot5_llama_L12_k2_m64_tsplit/map.pt"
  else
    echo "=== [Step 1a] Fitting Llama SELOT split map (L12, k=2, m=64) ==="
    GPU_IDS="${GPU_ONE}" STAGES="label,extract,fit" \
      RUN_ID="selot5_llama_L12_k2_m64_tsplit_cost" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${LLAMA_CFG}" \
      EXTRA_SETS="model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128" \
      bash run_stages.sh
  fi
fi

ALPHASTEER_MAP="${WORK}/maps/alphasteer_llama_lr1.25_cost/map.pt"
if [ ! -f "${ALPHASTEER_MAP}" ]; then
  echo "=== [Step 1b] Fitting AlphaSteer Llama 10-layer map (lr=1.25, 640 MiB) ==="
  GPU_IDS="${GPU_ONE}" STAGES="label,extract,fit" \
    RUN_ID="alphasteer_llama_lr1.25_cost" MODEL="llama3.1-8b" METHOD="alphasteer" DATA_CONFIG="${LLAMA_CFG}" \
    EXTRA_SETS="method.lambda_reg=1.25 fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128" \
    bash run_stages.sh
fi

echo "Using SELOT map:      ${SELOT_MAP}"
echo "Using AlphaSteer map: ${ALPHASTEER_MAP}"

# Step 2: Run Publication-Grade B200 Latency & Memory Benchmark
echo ""
echo ">>> [$(date '+%F %T')] Running clean B200 Table 6 Cost Benchmark <<<"
CUDA_VISIBLE_DEVICES="${GPU_ONE}" python scripts/measure_cost_b200.py \
  --model "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --ref-maps "${RAW_SRC}/rtx_ref/maps" \
  --selot-map "${SELOT_MAP}" \
  --alphasteer-map "${ALPHASTEER_MAP}" \
  --eval-file "data/eval/alpaca_eval.jsonl" \
  --harm-file "data/eval/attack_pair.jsonl" \
  --bs-batched 32 \
  --batched-rounds 10 \
  --online-prompts 14 \
  --mixed-rounds 4 \
  --prefill-repeats 35 \
  --new-tokens 128 \
  --cpu-threads 4 \
  --out "${OUT_DIR}/cost_llama3.1-8b_b200_clean.json"

echo ""
echo "=== [$(date '+%F %T')] B200 CLEAN LATENCY BENCHMARK COMPLETED ==="
