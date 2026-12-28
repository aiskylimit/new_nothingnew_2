#!/usr/bin/env bash
# SELOT (Selective Optimal Transport) — Offline Full-Flow Runner on B200 180 GB.
# 100% offline: loads models and datasets strictly from /mnt/local, zero outbound uploads/pushes.
# Logs to both console and local log file, and prints the aggregated evaluation summary table at the end.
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
mkdir -p "${WORK}" "${RESULTS_ROOT}" "${BASE_DIR}/tmp" "${BASE_DIR}/.cache/huggingface" "${BASE_DIR}/.cache/vllm"

export HF_HOME="${BASE_DIR}/.cache/huggingface"
export TMPDIR="${BASE_DIR}/tmp"
export VLLM_CACHE_ROOT="${BASE_DIR}/.cache/vllm"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SELOT_EMB_MODEL="${MODELS_DIR}/all-MiniLM-L6-v2"
export SELOT_ALPHASTEER_DIR="${RAW_SRC}/AlphaLab-USTC__AlphaSteer"

# B200 180 GB throughput settings (GPU 6)
export VENV="${VENV_PATH}"
export WORK RESULTS_ROOT MODELS_DIR
export ALLOW_VERSION_MISMATCH=1 MIN_FREE_MB=40000
export JUDGE_EXTRA="[]" STRONGREJECT=0 ALPACA=1 OVERREFUSAL=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SELOT_GEN_BATCH="${SELOT_GEN_BATCH:-128}"
export SELOT_GEN_BATCH_MAX="${SELOT_GEN_BATCH_MAX:-256}"
export SELOT_GEN_MEM_TARGET="${SELOT_GEN_MEM_TARGET:-0.85}"
export SELOT_VLLM_MAX_SEQS="${SELOT_VLLM_MAX_SEQS:-64}"
GPU_IDS="${GPU_IDS:-6}"

MASTER_LOG="${RESULTS_ROOT}/full_selot_b200_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT OFFLINE B200 RUN | GPU_IDS=${GPU_IDS} | BASE_DIR=${BASE_DIR}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

# ------------------------------------------------------------------
# Step 0: Offline Data Preparation (idempotent — skipped if present)
# ------------------------------------------------------------------
if [ ! -f "${ROOT}/data/fit_v3/benign.jsonl" ] || [ ! -f "${ROOT}/data/eval/math500.jsonl" ]; then
  echo "=== [Step 0] Preparing offline datasets from ${RAW_SRC} ==="
  python scripts/fetch_data.py --src "${RAW_SRC}"
  python scripts/prepare_eval.py
  python scripts/prepare_eval.py --model gemma2-9b
  # Build math500.jsonl from AlphaSteer's sampled 100 problems
  python - <<'PY'
import json
from pathlib import Path
import os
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

# Build Gemma data config (uses data/eval_gemma2-9b for attacks, shared eval for rest)
GEMMA_CFG="${WORK}/v3_gemma2-9b_no_llm_adaptive.yaml"
sed 's|data/eval/attack_|data/eval_gemma2-9b/attack_|g' configs/data/v3_no_llm_adaptive.yaml > "${GEMMA_CFG}"
LLAMA_CFG="configs/data/v3_no_llm_adaptive.yaml"

run_selot() {
  local run_id="$1" model="$2" dcfg="$3" extra="$4"
  echo ""
  echo ">>> [$(date '+%F %T')] STARTING RUN: ${run_id} (${model}) <<<"
  GPU_IDS="${GPU_IDS}" STAGES="label,extract,fit,generate,judge,summary" \
    RUN_ID="${run_id}" MODEL="${model}" METHOD="selot_v5" DATA_CONFIG="${dcfg}" \
    EXTRA_SETS="${extra} fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
}

# ------------------------------------------------------------------
# Phase 1: Main Pareto Figure 1 completion — Gemma-2-9B split (a=1.5, 2.0)
# ------------------------------------------------------------------
run_selot "selot5_gemma_L16_k5_m64_tsplit_a1.5_2.0" "gemma2-9b" "${GEMMA_CFG}" \
  "model.layers=[16] method.k=5 method.m=64 method.target=split steer.alphas=[1.5,2.0]"

# ------------------------------------------------------------------
# Phase 2: Full Hyperparameter Ablations on Llama-3.1-8B (L=12, a=0.6)
# (label + extract cached once on Llama and reused across all 11 runs!)
# ------------------------------------------------------------------
# 2.0 Anchor (reference main setting on same B200 environment)
run_selot "selot5_llama_L12_k2_m64_b100_a0.6_b200" "llama3.1-8b" "${LLAMA_CFG}" \
  "model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]"

# 2a. Benign cost beta in {50, 150} (completes {0, 1, 10, 50, 100, 150})
for b in 50 150; do
  run_selot "selot5_llama_L12_k2_m64_b${b}_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=2 method.m=64 method.beta=${b} method.target=split steer.alphas=[0.6]"
done

# 2b. Dimension m in {0, 16, 32, 128} (completes {0, 16, 32, 64, 128})
for m in 0 16 32 128; do
  run_selot "selot5_llama_L12_k2_m${m}_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=2 method.m=${m} method.beta=100 method.target=split steer.alphas=[0.6]"
done

# 2c. Transport rank k in {1, 5, 10, 20} (completes {1, 2, 5, 10, 20})
for k in 1 5 10 20; do
  run_selot "selot5_llama_L12_k${k}_m64_b100_a0.6" "llama3.1-8b" "${LLAMA_CFG}" \
    "model.layers=[12] method.k=${k} method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]"
done

# ------------------------------------------------------------------
# Phase 3: Table 14 completion — Gemma-2-9B split stopm (no P in selector)
# ------------------------------------------------------------------
run_selot "selot5_gemma_L16_k5_m64_tsplit_stopm_a2.5" "gemma2-9b" "${GEMMA_CFG}" \
  "model.layers=[16] method.k=5 method.m=64 method.target=split method.selector=topm steer.alphas=[2.5]"

# ------------------------------------------------------------------
# Final: Aggregate & print all evaluation results directly to console
# ------------------------------------------------------------------
python scripts/summarize_all.py --results-root "${RESULTS_ROOT}" --out "${RESULTS_ROOT}/results_summary_all.md"
echo "=== [$(date '+%F %T')] ALL SELOT B200 EXPERIMENTS COMPLETED ==="
