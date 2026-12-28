#!/usr/bin/env bash
# SELOT — Standalone Extra Runs on GPU 0 & GPU 1 (B200 180 GB), 100% independent of GPU 6 (project_commands.sh).
#   - GPU 0 (~2.2h): Llama-3.1-8B SELOT m=96 ablation (zero overlap with GPU 6's queue)
#   - GPU 1 (~5-6h): Phi-4-14B 5-point Pareto completion:
#       (1) AlphaSteer lr=10.0 at alphas=[0.2, 0.4, 0.7] (joins existing 0.0 & 1.0 -> 5 points)
#       (2) SELOT L15 k=1 m=64 at alpha=[3.5]             (joins existing 0.0, 1.5, 2.5, 4.5 -> 5 points)
# Prerequisite: run '#d' on selot/download.txt once so /mnt/local/.../selot/models/phi-4 is present.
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
mkdir -p "${WORK}" "${RESULTS_ROOT}" "${BASE_DIR}/.cache/huggingface"

export HF_HOME="${BASE_DIR}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SELOT_EMB_MODEL="${MODELS_DIR}/all-MiniLM-L6-v2"
export SELOT_ALPHASTEER_DIR="${RAW_SRC}/AlphaLab-USTC__AlphaSteer"

export VENV="${VENV_PATH}"
export WORK RESULTS_ROOT MODELS_DIR
export ALLOW_VERSION_MISMATCH=1 MIN_FREE_MB=40000
export JUDGE_EXTRA="[]" STRONGREJECT=0 ALPACA=1 OVERREFUSAL=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SELOT_GEN_MEM_TARGET="${SELOT_GEN_MEM_TARGET:-0.85}"
export SELOT_VLLM_MAX_SEQS="${SELOT_VLLM_MAX_SEQS:-64}"

GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="${RESULTS_ROOT}/selot_extra_g${GPU_A}_g${GPU_B}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT EXTRA RUNS | GPU ${GPU_A} (Llama m=96) & GPU ${GPU_B} (Phi-4-14B Pareto)"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

for g in "${GPU_A}" "${GPU_B}"; do
  FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${g}" | tr -d ' ')
  echo "Pre-check GPU ${g}: ${FREE_MB} MiB free"
  if [ "${FREE_MB}" -lt "${MIN_FREE_MB}" ]; then
    echo "ERROR: GPU ${g} has only ${FREE_MB} MiB free (need >= ${MIN_FREE_MB} MiB)" >&2
    exit 1
  fi
done

DATA_CFG="configs/data/v3_no_llm_adaptive.yaml"

# ------------------------------------------------------------------
# Worker GPU 0: Llama-3.1-8B SELOT m=96 (reuses cached acts/llama3.1-8b read-only)
# ------------------------------------------------------------------
worker_gpu_a() {
  local g="${GPU_A}"
  local tmp_g="${BASE_DIR}/tmp_g${g}"
  local vllm_g="${BASE_DIR}/.cache/vllm_g${g}"
  mkdir -p "${tmp_g}" "${vllm_g}"

  local rid="selot5_llama_L12_k2_m96_b100_a0.6"
  if [ -f "${RESULTS_ROOT}/results_${rid}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid} <<<"
    return 0
  fi

  local stages="label,extract,fit,generate,judge,summary"
  if [ -f "${WORK}/acts/llama3.1-8b/layers.json" ]; then
    stages="fit,generate,judge,summary"
  fi

  echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid} (stages=${stages}) <<<"
  TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
    SELOT_GEN_BATCH=128 SELOT_GEN_BATCH_MAX=256 \
    GPU_IDS="${g}" STAGES="${stages}" \
    RUN_ID="${rid}" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${DATA_CFG}" \
    EXTRA_SETS="model.layers=[12] method.k=2 method.m=96 method.beta=100 method.target=split steer.alphas=[0.6] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
  echo "=== [GPU${g}] [$(date '+%F %T')] WORKER GPU ${g} ALL DONE ==="
}

# ------------------------------------------------------------------
# Worker GPU 1: Phi-4-14B 5-point Pareto (AlphaSteer a=0.2,0.4,0.7 + SELOT a=3.5)
# ------------------------------------------------------------------
worker_gpu_b() {
  local g="${GPU_B}"
  local tmp_g="${BASE_DIR}/tmp_g${g}"
  local vllm_g="${BASE_DIR}/.cache/vllm_g${g}"
  mkdir -p "${tmp_g}" "${vllm_g}"

  if [ ! -f "${MODELS_DIR}/phi-4/config.json" ]; then
    echo "ERROR [GPU${g}]: ${MODELS_DIR}/phi-4/config.json not found! Run '#d' on selot/download.txt first." >&2
    return 1
  fi

  # 1. AlphaSteer lr=10.0 at alphas=[0.2, 0.4, 0.7] (extracts 10 layers incl. L15; joins existing 0.0 & 1.0)
  local rid_as="alphasteer_phi4-14b_lr10.0_pareto_a0.2_0.4_0.7"
  if [ -f "${RESULTS_ROOT}/results_${rid_as}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_as} <<<"
  else
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_as} <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=192 \
      GPU_IDS="${g}" STAGES="label,extract,fit,generate,judge,summary" \
      RUN_ID="${rid_as}" MODEL="phi4-14b" METHOD="alphasteer_phi4-14b" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="steer.alphas=[0.2,0.4,0.7] fit_data.engine=hf fit_data.batch_size=64 extract.batch_size=64 generate.batch_size=64 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_as} <<<"
  fi

  # 2. SELOT L15 k=1 m=64 target=ot at alpha=[3.5] (reuses cached acts/phi4-14b L15; joins existing 0.0,1.5,2.5,4.5)
  local rid_se="selot5_phi4-14b_L15_k1_m64_a3.5"
  if [ -f "${RESULTS_ROOT}/results_${rid_se}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_se} <<<"
  else
    local st_se="label,extract,fit,generate,judge,summary"
    if [ -f "${WORK}/acts/phi4-14b/layers.json" ]; then
      st_se="fit,generate,judge,summary"
    fi
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_se} (stages=${st_se}) <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=192 \
      GPU_IDS="${g}" STAGES="${st_se}" \
      RUN_ID="${rid_se}" MODEL="phi4-14b" METHOD="selot_v5" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="model.layers=[15] method.k=1 method.m=64 method.target=ot steer.alphas=[3.5] fit_data.engine=hf fit_data.batch_size=64 extract.batch_size=64 generate.batch_size=64 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_se} <<<"
  fi

  echo "=== [GPU${g}] [$(date '+%F %T')] WORKER GPU ${g} ALL DONE ==="
}

LOG_A="${RESULTS_ROOT}/worker_m96_gpu${GPU_A}_${TS}.log"
LOG_B="${RESULTS_ROOT}/worker_phi4_gpu${GPU_B}_${TS}.log"

echo "Launching Worker GPU ${GPU_A} (Llama m=96) and Worker GPU ${GPU_B} (Phi-4-14B Pareto) in parallel..."
( worker_gpu_a 2>&1 | tee -a "${LOG_A}" | sed -u "s/^/[GPU${GPU_A}] /" ) &
PID_A=$!
( worker_gpu_b 2>&1 | tee -a "${LOG_B}" | sed -u "s/^/[GPU${GPU_B}] /" ) &
PID_B=$!

RC_A=0
RC_B=0
wait "${PID_A}" || RC_A=$?
wait "${PID_B}" || RC_B=$?

echo ""
echo "=================================================================="
echo "EXTRA WORKERS FINISHED | GPU ${GPU_A} exit=${RC_A} | GPU ${GPU_B} exit=${RC_B}"
echo "=================================================================="

python scripts/summarize_all.py --results-root "${RESULTS_ROOT}" --out "${RESULTS_ROOT}/results_summary_all.md" || true

if [ "${RC_A}" -ne 0 ] || [ "${RC_B}" -ne 0 ]; then
  echo "ERROR: At least one worker failed (GPU ${GPU_A}: ${RC_A}, GPU ${GPU_B}: ${RC_B})." >&2
  exit 1
fi

echo "=== [$(date '+%F %T')] ALL EXTRA RUNS (Llama m=96 & Phi-4-14B Pareto) COMPLETED ==="
