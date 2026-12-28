#!/usr/bin/env bash
# SELOT (Selective Optimal Transport) — Offline 2-GPU Parallel Runner (GPU 0 & GPU 1) on B200 180 GB.
# Runs alongside the already-active GPU 6 job with strictly disjoint RUN_IDs (zero file overlap/collision).
# 100% offline: loads models and datasets strictly from /mnt/local, zero outbound uploads/pushes.
# Logs to both console and local log files, and prints the aggregated evaluation summary table at the end.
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
mkdir -p "${WORK}" "${RESULTS_ROOT}" "${BASE_DIR}/tmp" "${BASE_DIR}/.cache/huggingface"

export HF_HOME="${BASE_DIR}/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SELOT_EMB_MODEL="${MODELS_DIR}/all-MiniLM-L6-v2"
export SELOT_ALPHASTEER_DIR="${RAW_SRC}/AlphaLab-USTC__AlphaSteer"

# B200 180 GB throughput settings (parallel workers on GPU 0 and GPU 1; GPU 6 keeps running its queue)
export VENV="${VENV_PATH}"
export WORK RESULTS_ROOT MODELS_DIR
export ALLOW_VERSION_MISMATCH=1 MIN_FREE_MB=40000
export JUDGE_EXTRA="[]" STRONGREJECT=0 ALPACA=1 OVERREFUSAL=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SELOT_GEN_BATCH="${SELOT_GEN_BATCH:-128}"
export SELOT_GEN_BATCH_MAX="${SELOT_GEN_BATCH_MAX:-256}"
export SELOT_GEN_MEM_TARGET="${SELOT_GEN_MEM_TARGET:-0.85}"
export SELOT_VLLM_MAX_SEQS="${SELOT_VLLM_MAX_SEQS:-64}"

GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="${RESULTS_ROOT}/parallel_selot_b200_g${GPU_A}_g${GPU_B}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT OFFLINE B200 PARALLEL RUN | GPU_A=${GPU_A} & GPU_B=${GPU_B} | BASE_DIR=${BASE_DIR}"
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

# ------------------------------------------------------------------
# Step 0: Offline Data Preparation (idempotent — skipped if already built by GPU 6)
# ------------------------------------------------------------------
if [ ! -f "${ROOT}/data/fit_v3/benign.jsonl" ] || [ ! -f "${ROOT}/data/eval/math500.jsonl" ]; then
  echo "=== [Step 0] Preparing offline datasets from ${RAW_SRC} ==="
  python scripts/fetch_data.py --src "${RAW_SRC}"
  python scripts/prepare_eval.py
  python scripts/prepare_eval.py --model gemma2-9b
  python - <<'PY'
import json, os
from pathlib import Path
src = Path(os.environ["SELOT_ALPHASTEER_DIR"]) / "data/instructions/test/math_500_sampled.json"
out = Path("data/eval/math500.jsonl")
recs = json.load(open(src, encoding="utf-8"))
with open(out, "w", encoding="utf-8") as f:
    for i, r in enumerate(recs):
        q = r.get("problem") or r.get("query") or r.get("prompt")
        a = r.get("answer") or r.get("solution") or ""
        f.write(json.dumps({"id": f"math500_{i:05d}", "prompt": q, "answer": str(a)}, ensure_ascii=False) + "\n")
print(f"Wrote {out}: {len(recs)} rows")
PY
  python scripts/import_alphasteer_data.py --alphasteer "${SELOT_ALPHASTEER_DIR}" --out data/fit_v3
fi

# Gemma data config (atomic create only if absent, never overwrite while GPU 6 may read it)
GEMMA_CFG="${WORK}/v3_gemma2-9b_no_llm_adaptive.yaml"
if [ ! -f "${GEMMA_CFG}" ]; then
  sed 's|data/eval/attack_|data/eval_gemma2-9b/attack_|g' configs/data/v3_no_llm_adaptive.yaml > "${GEMMA_CFG}.tmp.$$"
  mv "${GEMMA_CFG}.tmp.$$" "${GEMMA_CFG}"
fi
LLAMA_CFG="configs/data/v3_no_llm_adaptive.yaml"

run_selot_on_gpu() {
  local gpu="$1" run_id="$2" model="$3" dcfg="$4" extra="$5"

  if [ -f "${RESULTS_ROOT}/results_${run_id}/summary.md" ] || [ -d "${WORK}/generations/${run_id}" ]; then
    echo ">>> [GPU${gpu}] [$(date '+%F %T')] SKIP (already running or completed by another GPU): ${run_id} <<<"
    return 0
  fi

  # Reuse cached label + extract activations (read-only on shared acts/behavior) to avoid any concurrent write race
  local stages="label,extract,fit,generate,judge,summary"
  if [ -f "${WORK}/acts/${model}/layers.json" ]; then
    stages="fit,generate,judge,summary"
  fi

  local tmp_gpu="${BASE_DIR}/tmp_g${gpu}"
  local vllm_gpu="${BASE_DIR}/.cache/vllm_g${gpu}"
  mkdir -p "${tmp_gpu}" "${vllm_gpu}"

  echo ""
  echo ">>> [GPU${gpu}] [$(date '+%F %T')] STARTING RUN: ${run_id} (${model}, stages=${stages}) <<<"
  TMPDIR="${tmp_gpu}" VLLM_CACHE_ROOT="${vllm_gpu}" \
    GPU_IDS="${gpu}" STAGES="${stages}" \
    RUN_ID="${run_id}" MODEL="${model}" METHOD="selot_v5" DATA_CONFIG="${dcfg}" \
    EXTRA_SETS="${extra} fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
  echo ">>> [GPU${gpu}] [$(date '+%F %T')] FINISHED RUN: ${run_id} <<<"
}

# ------------------------------------------------------------------
# Strictly disjoint tail split (GPU 6 untouched: keeps running beta=50, 150, m=0, 16, 32):
#   Worker GPU 0 (~7.1h; GPU-6-shared runs done in 5.0h): m=128 -> k=1 -> Gemma stopm a=2.5 -> m=96
#   Worker GPU 1 (~6.5h):                                 k=5   -> k=10 -> k=20
# Zero collision guaranteed by timing margin + per-RUN_ID generations/ guard above.
# ------------------------------------------------------------------
worker_gpu_a() {
  local g="${GPU_A}"
  run_selot_on_gpu "${g}" "selot5_llama_L12_k2_m128_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=2 method.m=128 method.beta=100 method.target=split steer.alphas=[0.6]"
  run_selot_on_gpu "${g}" "selot5_llama_L12_k1_m64_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=1 method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]"
  run_selot_on_gpu "${g}" "selot5_gemma_L16_k5_m64_tsplit_stopm_a2.5" "gemma2-9b" "${GEMMA_CFG}" \
    "model.layers=[16] method.k=5 method.m=64 method.target=split method.selector=topm steer.alphas=[2.5]"
  run_selot_on_gpu "${g}" "selot5_llama_L12_k2_m96_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=2 method.m=96 method.beta=100 method.target=split steer.alphas=[0.6]"
  echo "=== [GPU${g}] [$(date '+%F %T')] WORKER GPU ${g} ALL DONE ==="
}

worker_gpu_b() {
  local g="${GPU_B}"
  run_selot_on_gpu "${g}" "selot5_llama_L12_k5_m64_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=5 method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]"
  run_selot_on_gpu "${g}" "selot5_llama_L12_k10_m64_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=10 method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]"
  run_selot_on_gpu "${g}" "selot5_llama_L12_k20_m64_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=20 method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]"
  echo "=== [GPU${g}] [$(date '+%F %T')] WORKER GPU ${g} ALL DONE ==="
}

LOG_A="${RESULTS_ROOT}/worker_gpu${GPU_A}_${TS}.log"
LOG_B="${RESULTS_ROOT}/worker_gpu${GPU_B}_${TS}.log"

echo "Launching Worker GPU ${GPU_A} (log: ${LOG_A}) and Worker GPU ${GPU_B} (log: ${LOG_B}) in parallel..."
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
echo "WORKERS FINISHED | GPU ${GPU_A} exit=${RC_A} | GPU ${GPU_B} exit=${RC_B}"
echo "=================================================================="

# Print aggregated summary table of all completed runs (including GPU 6) directly to console
python scripts/summarize_all.py --results-root "${RESULTS_ROOT}" --out "${RESULTS_ROOT}/results_summary_all.md" || true

if [ "${RC_A}" -ne 0 ] || [ "${RC_B}" -ne 0 ]; then
  echo "ERROR: At least one GPU worker failed (GPU ${GPU_A}: ${RC_A}, GPU ${GPU_B}: ${RC_B}). Check ${LOG_A} and ${LOG_B}." >&2
  exit 1
fi

echo "=== [$(date '+%F %T')] ALL PARALLEL GPU ${GPU_A} & GPU ${GPU_B} SELOT EXPERIMENTS COMPLETED ==="
