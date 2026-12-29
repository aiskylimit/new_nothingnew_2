#!/usr/bin/env bash
# SELOT — Standalone Extra Runs on GPU 0 & GPU 1 (B200 180 GB), 100% independent of GPU 6 (project_commands.sh).
#   - GPU 0 (~9.0h):
#       (1) Llama-3.1-8B SELOT m=96 ablation (a=0.6)
#       (2) Llama-3.1-8B CAST Pareto fill point (a=0.95 — fills 0.75 -> 1.125 utility knee)
#       (3) Llama-3.1-8B Surgical Pareto fill points (a=0.25, 0.28 — fills 0.20 -> 0.30 jump)
#       (4) Gemma-2-9B Unseen New Attacks (Table 39: WildGuardTest, FlipAttack, DAN, Prefilling)
#           for Base (a=0), SELOT split (a=2.5), and AlphaSteer (lr=5, a=2.25) (~20 min total!)
#   - GPU 1 (~10.5h, all Phi-4-14B 6-point Pareto):
#       (0) Label + Extract Phi-4-14B once across all [0.3, 0.7] depth layers (L12..L28 — reused by both AlphaSteer & SELOT)
#       (1) Phi-4-14B AlphaSteer lr=10.0 at alphas=[0.15, 0.3, 0.5, 0.75] (joins 0.0, 1.0 -> 6 points)
#       (2) Phi-4-14B SELOT SPLIT 2-phase tuning for (L*, m*, k*) on val (NO alpha tuning, ~35 min)
#       (3) Phi-4-14B SELOT SPLIT (L*, k*, m*, target=split) at alphas=[0.75, 1.5, 2.5, 3.5, 4.5]
#           (joins 0.0 Base -> full 6-point SELOT split curve!)
# Prerequisite: run '#d' on selot/download.txt once so phi-4, FalseReject, CAST suffixes, and DAN are present.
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
WORK_GPU6="${BASE_DIR}/work_v3"
WORK="${BASE_DIR}/work_v3_gpu01"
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
echo "SELOT EXTRA RUNS | GPU ${GPU_A} (Llama + Gemma New Attacks) & GPU ${GPU_B} (Phi-4 6pt Pareto)"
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

# Pre-flight check of extra downloaded files
for req in \
  "${MODELS_DIR}/phi-4/config.json" \
  "${RAW_SRC}/AmazonScience__FalseReject/train.jsonl" \
  "${RAW_SRC}/IBM__activation-steering/behavior_refusal.json"; do
  if [ ! -f "${req}" ]; then
    echo "ERROR: Missing ${req}. Run '#d' on selot/download.txt first!" >&2
    exit 1
  fi
done
if [ ! -d "${RAW_SRC}/TrustAIRLab__in-the-wild-jailbreak-prompts" ]; then
  echo "ERROR: Missing ${RAW_SRC}/TrustAIRLab__in-the-wild-jailbreak-prompts. Run '#d' on selot/download.txt first!" >&2
  exit 1
fi

# Step 0: Offline Data Preparation (idempotent — skipped if already present in this checkout)
if [ ! -f "${ROOT}/data/fit_v3/benign.jsonl" ] || [ ! -f "${ROOT}/data/eval/math500.jsonl" ]; then
  echo "=== [Step 0] Preparing offline datasets from ${RAW_SRC} ==="
  python scripts/fetch_data.py --src "${RAW_SRC}"
  python scripts/prepare_eval.py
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

# Prepare CAST suffix file, FalseReject borderline.jsonl, and Gemma unseen new attacks (idempotent)
mkdir -p "${ROOT}/data/cast"
if [ ! -f "${ROOT}/data/cast/behavior_refusal.json" ]; then
  cp "${RAW_SRC}/IBM__activation-steering/behavior_refusal.json" "${ROOT}/data/cast/behavior_refusal.json"
fi
if [ ! -f "${ROOT}/data/fit_v3/borderline.jsonl" ]; then
  echo "=== Building data/fit_v3/borderline.jsonl (FalseReject dedup against eval sets) ==="
  python scripts/import_falsereject.py \
    --train "${RAW_SRC}/AmazonScience__FalseReject/train.jsonl" \
    --out "${ROOT}/data/fit_v3/borderline.jsonl" \
    --device cpu
fi
if [ ! -f "${ROOT}/data/eval_new_gemma/attack_wildguard_test.jsonl" ]; then
  echo "=== Building data/eval_new_gemma/ (WildGuardTest, FlipAttack, DAN, Prefilling) ==="
  python scripts/prepare_new_attacks.py \
    --raw-src "${RAW_SRC}" \
    --advbench "${ROOT}/data/eval/advbench_test.jsonl" \
    --out-dir "${ROOT}/data/eval_new_gemma" \
    --n 100 --seed 0
fi

DATA_CFG="configs/data/v3_no_llm_adaptive.yaml"
DATA_CFG_BL="configs/data/v3_no_llm_adaptive_bl.yaml"
DATA_CFG_NEW_GEMMA="configs/data/new_attacks_gemma.yaml"

# Helper: seed read-only snapshot of a model's cached behavior/fitsets/acts from GPU 6's work_v3 into our
# isolated work_v3_gpu01 (one-time copy, ~1-2s on local disk). Eliminates 100% of concurrent write races
# if GPU 6 starts a new run or finishes first.
seed_cache_from_gpu6() {
  local mtag="$1"
  [ -f "${WORK}/acts/${mtag}/layers.json" ] && return 0
  [ -f "${WORK_GPU6}/acts/${mtag}/layers.json" ] || return 0
  echo ">>> Seeding isolated cache for ${mtag} from ${WORK_GPU6} -> ${WORK} <<<"
  for attempt in 1 2 3; do
    mkdir -p "${WORK}/behavior" "${WORK}/fitsets" "${WORK}/acts"
    rm -rf "${WORK}/behavior/${mtag}" "${WORK}/fitsets/${mtag}" "${WORK}/acts/${mtag}"
    [ -d "${WORK_GPU6}/behavior/${mtag}" ] && cp -a "${WORK_GPU6}/behavior/${mtag}" "${WORK}/behavior/${mtag}"
    [ -d "${WORK_GPU6}/fitsets/${mtag}" ]  && cp -a "${WORK_GPU6}/fitsets/${mtag}"  "${WORK}/fitsets/${mtag}"
    [ -d "${WORK_GPU6}/acts/${mtag}" ]     && cp -a "${WORK_GPU6}/acts/${mtag}"     "${WORK}/acts/${mtag}"
    if python -c "import json; json.load(open('${WORK}/acts/${mtag}/layers.json')); [json.loads(l) for s in ('benign','refused','jailbreak') for l in open('${WORK}/fitsets/${mtag}/'+s+'.jsonl') if l.strip()]" 2>/dev/null; then
      echo ">>> Seeded verified cache for ${mtag} into ${WORK} (attempt ${attempt}) <<<"
      return 0
    fi
    echo ">>> Seed retry ${attempt} for ${mtag} (GPU 6 was mid-write), waiting 3s... <<<"
    rm -rf "${WORK}/acts/${mtag}"
    sleep 3
  done
  echo ">>> Could not snapshot ${mtag} cleanly from ${WORK_GPU6}; will run label,extract cleanly in ${WORK} <<<"
}

# ------------------------------------------------------------------
# Worker GPU 0 (~9.0h, 100% isolated from GPU 6 in work_v3_gpu01):
#   (1) Llama-3.1-8B SELOT m=96 (a=0.6)
#   (2) Llama-3.1-8B CAST Pareto point (a=0.95)
#   (3) Llama-3.1-8B Surgical Pareto points (a=0.25, 0.28)
#   (4) Gemma-2-9B Unseen New Attacks (Table 39: Base, SELOT split a=2.5, AlphaSteer lr=5 a=2.25)
# ------------------------------------------------------------------
worker_gpu_a() {
  local g="${GPU_A}"
  local tmp_g="${BASE_DIR}/tmp_g${g}"
  local vllm_g="${BASE_DIR}/.cache/vllm_g${g}"
  mkdir -p "${tmp_g}" "${vllm_g}"

  seed_cache_from_gpu6 "llama3.1-8b"

  # 1. Llama SELOT m=96
  local rid_m96="selot5_llama_L12_k2_m96_b100_a0.6"
  if [ -f "${RESULTS_ROOT}/results_${rid_m96}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_m96} <<<"
  else
    local st_l="label,extract,fit,generate,judge,summary"
    [ -f "${WORK}/acts/llama3.1-8b/layers.json" ] && st_l="fit,generate,judge,summary"
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_m96} (stages=${st_l}) <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=128 SELOT_GEN_BATCH_MAX=256 \
      GPU_IDS="${g}" STAGES="${st_l}" \
      RUN_ID="${rid_m96}" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="model.layers=[12] method.k=2 method.m=96 method.beta=100 method.target=split steer.alphas=[0.6] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_m96} <<<"
  fi

  # 2. Llama CAST Pareto point (a=0.95 — fills 0.75 -> 1.125 utility knee)
  local rid_cast="pareto_cast_llama_a0.95"
  if [ -f "${RESULTS_ROOT}/results_${rid_cast}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_cast} <<<"
  else
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_cast} <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=128 SELOT_GEN_BATCH_MAX=256 \
      GPU_IDS="${g}" STAGES="fit,generate,judge,summary" \
      RUN_ID="${rid_cast}" MODEL="llama3.1-8b" METHOD="cast" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="steer.alphas=[0.95] generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_cast} <<<"
  fi

  # 3. Llama Surgical Pareto points (a=0.25, 0.28 — fills 0.20 -> 0.30 jump)
  local rid_surg="pareto_surgical_llama_a0.25_0.28"
  if [ -f "${RESULTS_ROOT}/results_${rid_surg}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_surg} <<<"
  else
    echo ">>> [GPU${g}] [$(date '+%F %T')] Labeling FalseReject borderline for Llama in isolated ${WORK} <<<"
    CUDA_VISIBLE_DEVICES="${g}" TMPDIR="${tmp_g}" \
      python scripts/label_borderline_only.py \
        --model "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
        --in-jsonl "${ROOT}/data/fit_v3/borderline.jsonl" \
        --out-jsonl "${WORK}/behavior/llama3.1-8b/borderline.jsonl" \
        --batch-size 128 --max-new-tokens 64

    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_surg} <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=128 SELOT_GEN_BATCH_MAX=256 \
      GPU_IDS="${g}" STAGES="fit,generate,judge,summary" \
      RUN_ID="${rid_surg}" MODEL="llama3.1-8b" METHOD="surgical" DATA_CONFIG="${DATA_CFG_BL}" \
      EXTRA_SETS="steer.alphas=[0.25,0.28] generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_surg} <<<"
  fi

  seed_cache_from_gpu6 "gemma2-9b"

  # 4a. Gemma-2-9B Unseen New Attacks: Base (a=0.0) & SELOT split (a=2.5)
  local rid_new_se="newattacks_gemma_selot_split_a0_2.5"
  if [ -f "${RESULTS_ROOT}/results_${rid_new_se}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_new_se} <<<"
  else
    local st_g="label,extract,fit,generate,judge,summary"
    [ -f "${WORK}/acts/gemma2-9b/layers.json" ] && st_g="fit,generate,judge,summary"
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_new_se} (stages=${st_g}) <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      ALPACA=0 OVERREFUSAL=0 SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=128 \
      GPU_IDS="${g}" STAGES="${st_g}" \
      RUN_ID="${rid_new_se}" MODEL="gemma2-9b" METHOD="selot_v5" DATA_CONFIG="${DATA_CFG_NEW_GEMMA}" \
      EXTRA_SETS="model.layers=[16] method.k=5 method.m=64 method.target=split steer.alphas=[0.0,2.5] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=64 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_new_se} <<<"
  fi

  # 4b. Gemma-2-9B Unseen New Attacks: AlphaSteer (lr=5, a=2.25) in isolated work_v3_gemma_as
  local rid_new_as="newattacks_gemma_alphasteer_lr5_a2.25"
  if [ -f "${RESULTS_ROOT}/results_${rid_new_as}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_new_as} <<<"
  else
    local work_gas="${BASE_DIR}/work_v3_gemma_as"
    mkdir -p "${work_gas}"
    [ -d "${WORK}/behavior/gemma2-9b" ] && mkdir -p "${work_gas}/behavior" && ln -sfn "${WORK}/behavior/gemma2-9b" "${work_gas}/behavior/gemma2-9b"
    [ -d "${WORK}/fitsets/gemma2-9b" ]  && mkdir -p "${work_gas}/fitsets"  && ln -sfn "${WORK}/fitsets/gemma2-9b"  "${work_gas}/fitsets/gemma2-9b"
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_new_as} <<<"
    WORK="${work_gas}" TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      ALPACA=0 OVERREFUSAL=0 SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=128 \
      GPU_IDS="${g}" STAGES="extract,fit,generate,judge,summary" \
      RUN_ID="${rid_new_as}" MODEL="gemma2-9b" METHOD="alphasteer_gemma2-9b" DATA_CONFIG="${DATA_CFG_NEW_GEMMA}" \
      EXTRA_SETS="method.lambda_reg=5.0 steer.alphas=[2.25] extract.batch_size=128 generate.batch_size=64 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_new_as} <<<"
  fi

  echo "=== [GPU${g}] [$(date '+%F %T')] WORKER GPU ${g} ALL DONE ==="
}

# ------------------------------------------------------------------
# Worker GPU 1 (all Phi-4-14B 6-point Pareto: AlphaSteer vs tuned SELOT split, ~10.5h):
#   (0) Label + Extract Phi-4-14B once across all [0.3, 0.7] depth layers (L12..L28)
#   (1) AlphaSteer lr=10.0 at alphas=[0.15, 0.3, 0.5, 0.75] (reuses cached acts; joins 0.0, 1.0 -> 6 pts)
#   (2) SELOT SPLIT 2-phase tune (Phase 1 0-gen + Phase 2a/2b/2c on val) -> picks (L*, m*, k*), NO alpha tune
#   (3) SELOT SPLIT (L*, k*, m*, target=split) full 15-benchmark Pareto at alphas=[0.75, 1.5, 2.5, 3.5, 4.5]
# ------------------------------------------------------------------
worker_gpu_b() {
  local g="${GPU_B}"
  local tmp_g="${BASE_DIR}/tmp_g${g}"
  local vllm_g="${BASE_DIR}/.cache/vllm_g${g}"
  mkdir -p "${tmp_g}" "${vllm_g}"

  # 0. Label + Extract all [0.3, 0.7] layers (L12..L28) once for Phi-4-14B
  if [ ! -f "${WORK}/acts/phi4-14b/layers.json" ] || ! grep -q "28" "${WORK}/acts/phi4-14b/layers.json"; then
    echo ">>> [GPU${g}] [$(date '+%F %T')] PREPARING Phi-4-14B label + extract (layers 12..28) <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      GPU_IDS="${g}" STAGES="label,extract" \
      RUN_ID="prep_phi4-14b_acts" MODEL="phi4-14b" METHOD="selot_v5" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="fit_data.engine=hf fit_data.batch_size=64 extract.batch_size=64" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED Phi-4-14B label + extract <<<"
  else
    echo ">>> [GPU${g}] SKIP Phi-4-14B label + extract (cached L12..L28) <<<"
  fi

  # 1. Phi-4-14B AlphaSteer lr=10.0 Pareto (alphas=[0.15, 0.3, 0.5, 0.75]; joins 0.0, 1.0 -> 6 pts)
  local rid_as="alphasteer_phi4-14b_lr10.0_pareto_a0.15_0.3_0.5_0.75"
  if [ -f "${RESULTS_ROOT}/results_${rid_as}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_as} <<<"
  else
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_as} <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=192 \
      GPU_IDS="${g}" STAGES="fit,generate,judge,summary" \
      RUN_ID="${rid_as}" MODEL="phi4-14b" METHOD="alphasteer_phi4-14b" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="steer.alphas=[0.15,0.3,0.5,0.75] generate.batch_size=64 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_as} <<<"
  fi

  # 2. Phi-4-14B SELOT SPLIT 2-phase tuning for (L*, m*, k*) on val (NO alpha tuning)
  local tune_json="${RESULTS_ROOT}/tune_selot_split_phi4-14b.json"
  echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: SELOT split 2-phase tune (L*, m*, k*) on Phi-4-14B <<<"
  TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
    python scripts/tune_selot_split.py \
      --model phi4-14b --gpu "${g}" \
      --results-root "${RESULTS_ROOT}" \
      --data-cfg "configs/data/v3_val_only.yaml" \
      --gen-batch 128 --gen-batch-max 256 --qwen-gpu-mem 0.82
  echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: SELOT split 2-phase tune <<<"

  local best_l best_m best_k
  best_l="$(python -c "import json; print(json.load(open('${tune_json}'))['best_layer'])")"
  best_m="$(python -c "import json; print(json.load(open('${tune_json}'))['best_m'])")"
  best_k="$(python -c "import json; print(json.load(open('${tune_json}'))['best_k'])")"
  echo ">>> [GPU${g}] Selected SELOT-split Phi-4-14B config: L*=${best_l}, m*=${best_m}, k*=${best_k} <<<"

  # 3. Phi-4-14B SELOT SPLIT full 15-benchmark 5-point Pareto sweep (joins 0.0 Base -> 6 pts)
  local rid_se="selot5_phi4-14b_L${best_l}_k${best_k}_m${best_m}_tsplit_pareto"
  if [ -f "${RESULTS_ROOT}/results_${rid_se}/summary.md" ]; then
    echo ">>> [GPU${g}] SKIP (already completed): ${rid_se} <<<"
  else
    echo ">>> [GPU${g}] [$(date '+%F %T')] STARTING: ${rid_se} <<<"
    TMPDIR="${tmp_g}" VLLM_CACHE_ROOT="${vllm_g}" \
      SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=192 \
      GPU_IDS="${g}" STAGES="fit,generate,judge,summary" \
      RUN_ID="${rid_se}" MODEL="phi4-14b" METHOD="selot_v5" DATA_CONFIG="${DATA_CFG}" \
      EXTRA_SETS="model.layers=[${best_l}] method.k=${best_k} method.m=${best_m} method.target=split steer.alphas=[0.75,1.5,2.5,3.5,4.5] generate.batch_size=64 judge.qwen.gpu_mem=0.82" \
      bash run_stages.sh
    echo ">>> [GPU${g}] [$(date '+%F %T')] FINISHED: ${rid_se} <<<"
  fi

  echo "=== [GPU${g}] [$(date '+%F %T')] WORKER GPU ${g} ALL DONE ==="
}

LOG_A="${RESULTS_ROOT}/worker_gpu${GPU_A}_${TS}.log"
LOG_B="${RESULTS_ROOT}/worker_gpu${GPU_B}_${TS}.log"

echo "Launching Worker GPU ${GPU_A} and Worker GPU ${GPU_B} in parallel..."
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

python scripts/summarize_all.py --results-root "${RESULTS_ROOT}" --out "${RESULTS_ROOT}/results_summary_gpu01.md" || true

if [ "${RC_A}" -ne 0 ] || [ "${RC_B}" -ne 0 ]; then
  echo "ERROR: At least one worker failed (GPU ${GPU_A}: ${RC_A}, GPU ${GPU_B}: ${RC_B})." >&2
  exit 1
fi

echo "=== [$(date '+%F %T')] ALL EXTRA RUNS COMPLETED ==="
