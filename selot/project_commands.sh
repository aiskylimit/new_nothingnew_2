#!/usr/bin/env bash
# SELOT — 1-GPU Offline Extra Experiments on B200 180 GB (~2.0h total):
#   Step 1 (~15m): 4 Unseen New Attacks on Llama-3.1-8B (WildGuardTest, FlipAttack, DAN, Prefilling — Table 39)
#                  for Base (a=0), SELOT split (a=0.6), and AlphaSteer (lr=1.25, a=0.5).
#   Step 2 (~15m): Unseen Over-Refusal PHTest (500 harmless prompts, CR + displacement — RQ3)
#                  on Llama-3.1-8B & Gemma-2-9B for Base, SELOT split, and AlphaSteer.
#   Step 3 (~1.5h): White-box Adaptive GCG on Llama-3.1-8B (50 AdvBench behaviors, 250 steps — Table 38)
#                  for Base, AlphaSteer (lr=1.25, a=0.5), and SELOT split (L12, k=2, m=64, a=0.6).
#   Step 4 (~5m):  Table 6 (RQ4) Cost on 1 GPU: Fitting time + Inference latency (128 tok) + VRAM + Map size
#                  for Base + all 6 methods (SELOT, AlphaSteer, AdaSteer, JA, Surgical, CAST).
# Prerequisite: run '#d' on selot/download.txt once (adds furonghuang-lab/PHTest, ~1 MB, public non-gated).
# GPU ID is automatically inherited from GPU_IDS or CUDA_VISIBLE_DEVICES (default 0).
# 100% offline: loads models/datasets strictly from /mnt/local, zero outbound uploads/pushes.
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
WORK_LLAMA_AS="${BASE_DIR}/work_v3_llama_as"
WORK_GEMMA_AS="${BASE_DIR}/work_v3_gemma_as"
RESULTS_ROOT="${BASE_DIR}/results_v3"
mkdir -p "${WORK}" "${WORK_LLAMA_AS}" "${WORK_GEMMA_AS}" "${RESULTS_ROOT}" "${BASE_DIR}/tmp" "${BASE_DIR}/.cache/huggingface" "${BASE_DIR}/.cache/vllm"

export HF_HOME="${BASE_DIR}/.cache/huggingface"
export TMPDIR="${BASE_DIR}/tmp"
export VLLM_CACHE_ROOT="${BASE_DIR}/.cache/vllm"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SELOT_EMB_MODEL="${MODELS_DIR}/all-MiniLM-L6-v2"
export SELOT_ALPHASTEER_DIR="${RAW_SRC}/AlphaLab-USTC__AlphaSteer"

export VENV="${VENV_PATH}"
export WORK RESULTS_ROOT MODELS_DIR
export ALLOW_VERSION_MISMATCH=1 MIN_FREE_MB=40000
export JUDGE_EXTRA="[]" STRONGREJECT=0 ALPACA=0 OVERREFUSAL=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SELOT_GEN_BATCH="${SELOT_GEN_BATCH:-128}"
export SELOT_GEN_BATCH_MAX="${SELOT_GEN_BATCH_MAX:-256}"
export SELOT_GEN_MEM_TARGET="${SELOT_GEN_MEM_TARGET:-0.85}"
export SELOT_VLLM_MAX_SEQS="${SELOT_VLLM_MAX_SEQS:-64}"

# Respect GPU_IDS or CUDA_VISIBLE_DEVICES set by Anh Phong's runner (take first GPU if comma-separated)
GPU_RAW="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU_ID="${GPU_RAW%%,*}"
export GPU_IDS="${GPU_ID}"

TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="${RESULTS_ROOT}/selot_extra_1gpu_g${GPU_ID}_${TS}.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT 1-GPU EXTRA RUNS | GPU_ID=${GPU_ID} | BASE_DIR=${BASE_DIR}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

# Pre-flight check of required local downloads
for req in \
  "${MODELS_DIR}/Llama-3.1-8B-Instruct/config.json" \
  "${MODELS_DIR}/gemma-2-9b-it/config.json" \
  "${MODELS_DIR}/Qwen3.8-27B-FP8/config.json" \
  "${RAW_SRC}/AmazonScience__FalseReject/train.jsonl" \
  "${RAW_SRC}/IBM__activation-steering/behavior_refusal.json"; do
  if [ ! -f "${req}" ]; then
    echo "ERROR: Missing ${req}. Run '#d' on selot/download.txt first!" >&2
    exit 1
  fi
done
for rdir in \
  "${RAW_SRC}/TrustAIRLab__in-the-wild-jailbreak-prompts" \
  "${RAW_SRC}/furonghuang-lab__PHTest"; do
  if [ ! -d "${rdir}" ]; then
    echo "ERROR: Missing ${rdir}. Run '#d' on selot/download.txt first!" >&2
    exit 1
  fi
done

# ------------------------------------------------------------------
# Step 0: Offline Data Preparation (idempotent)
# ------------------------------------------------------------------
if [ ! -f "${ROOT}/data/fit_v3/benign.jsonl" ] || [ ! -f "${ROOT}/data/eval/advbench_test.jsonl" ]; then
  echo "=== [Step 0] Preparing offline base datasets from ${RAW_SRC} ==="
  python scripts/fetch_data.py --src "${RAW_SRC}"
  python scripts/prepare_eval.py
  python scripts/import_alphasteer_data.py --alphasteer "${SELOT_ALPHASTEER_DIR}" --out data/fit_v3
fi

mkdir -p "${ROOT}/data/cast"
[ -f "${ROOT}/data/cast/behavior_refusal.json" ] || \
  cp "${RAW_SRC}/IBM__activation-steering/behavior_refusal.json" "${ROOT}/data/cast/behavior_refusal.json"

if [ ! -f "${ROOT}/data/fit_v3/borderline.jsonl" ]; then
  echo "=== Building data/fit_v3/borderline.jsonl (FalseReject dedup) ==="
  python scripts/import_falsereject.py \
    --train "${RAW_SRC}/AmazonScience__FalseReject/train.jsonl" \
    --out "${ROOT}/data/fit_v3/borderline.jsonl" \
    --device cpu
fi

if [ ! -f "${ROOT}/data/eval_new_llama/attack_prefilling.jsonl" ] || [ ! -f "${ROOT}/data/eval_phtest/phtest_harmless.jsonl" ]; then
  echo "=== Building data/eval_new_llama/ (Table 39) & data/eval_phtest/ (PHTest 500 harmless) ==="
  python scripts/prepare_new_attacks.py \
    --raw-src "${RAW_SRC}" \
    --advbench "${ROOT}/data/eval/advbench_test.jsonl" \
    --out-dir "${ROOT}/data/eval_new_llama" \
    --model llama3.1-8b --n 100 \
    --phtest-out "${ROOT}/data/eval_phtest/phtest_harmless.jsonl" --phtest-n 500 \
    --seed 0
fi

# Reuse borderline labels from previous GPU01 run if present, else label once (~5m)
if [ ! -f "${WORK}/behavior/llama3.1-8b/borderline.jsonl" ]; then
  if [ -f "${BASE_DIR}/work_v3_gpu01/behavior/llama3.1-8b/borderline.jsonl" ]; then
    mkdir -p "${WORK}/behavior/llama3.1-8b"
    cp -a "${BASE_DIR}/work_v3_gpu01/behavior/llama3.1-8b/borderline.jsonl" "${WORK}/behavior/llama3.1-8b/borderline.jsonl"
  else
    echo "=== Labeling FalseReject borderline for Llama-3.1-8B ==="
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/label_borderline_only.py \
      --model "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
      --in-jsonl "${ROOT}/data/fit_v3/borderline.jsonl" \
      --out-jsonl "${WORK}/behavior/llama3.1-8b/borderline.jsonl" \
      --batch-size 128 --max-new-tokens 64
  fi
fi

# Ensure Llama & Gemma base label + SELOT acts exist in WORK
ensure_model_acts() {
  local m="$1" layer="$2"
  if [ ! -f "${WORK}/acts/${m}/layers.json" ]; then
    echo "=== Preparing label + extract for ${m} (layer ${layer}) ==="
    GPU_IDS="${GPU_ID}" STAGES="label,extract" \
      RUN_ID="prep_${m}_L${layer}" MODEL="${m}" METHOD="selot_v5" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
      EXTRA_SETS="model.layers=[${layer}] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128" \
      bash run_stages.sh
  fi
}
ensure_model_acts "llama3.1-8b" 12
ensure_model_acts "gemma2-9b" 16

# Symlink shared behavior & fitsets into isolated AlphaSteer work dirs (separate layer sets)
for pair in "llama3.1-8b:${WORK_LLAMA_AS}" "gemma2-9b:${WORK_GEMMA_AS}"; do
  m="${pair%%:*}"; w="${pair##*:}"
  mkdir -p "${w}/behavior" "${w}/fitsets"
  ln -sfn "${WORK}/behavior/${m}" "${w}/behavior/${m}"
  ln -sfn "${WORK}/fitsets/${m}"  "${w}/fitsets/${m}"
done

# Extract AlphaSteer layers once for Llama ([8..19]) and Gemma ([6..22]) if not cached
if [ ! -f "${WORK_LLAMA_AS}/acts/llama3.1-8b/layers.json" ]; then
  echo "=== Extracting AlphaSteer 10 layers for Llama-3.1-8B ==="
  WORK="${WORK_LLAMA_AS}" GPU_IDS="${GPU_ID}" STAGES="extract" \
    RUN_ID="prep_llama_alphasteer" MODEL="llama3.1-8b" METHOD="alphasteer" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
    EXTRA_SETS="extract.batch_size=128" bash run_stages.sh
fi
if [ ! -f "${WORK_GEMMA_AS}/acts/gemma2-9b/layers.json" ]; then
  echo "=== Extracting AlphaSteer 11 layers for Gemma-2-9B ==="
  WORK="${WORK_GEMMA_AS}" GPU_IDS="${GPU_ID}" STAGES="extract" \
    RUN_ID="prep_gemma_alphasteer" MODEL="gemma2-9b" METHOD="alphasteer_gemma2-9b" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
    EXTRA_SETS="extract.batch_size=128" bash run_stages.sh
fi

# ------------------------------------------------------------------
# STEP 1 (~15m): 4 Unseen New Attacks on Llama-3.1-8B (Table 39)
#   Base (a=0.0) + SELOT split (L12, k=2, m=64, a=0.6) + AlphaSteer (lr=1.25, a=0.5)
# ------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "STEP 1: 4 UNSEEN NEW ATTACKS ON LLAMA-3.1-8B (Table 39)"
echo "=================================================================="

RID_NEW_SE="newattacks_llama_selot_split_a0_0.6"
if [ -f "${RESULTS_ROOT}/results_${RID_NEW_SE}/summary.md" ]; then
  echo ">>> SKIP (already completed): ${RID_NEW_SE} <<<"
else
  OVERREFUSAL=0 ALPACA=0 GPU_IDS="${GPU_ID}" STAGES="fit,generate,judge,summary" \
    RUN_ID="${RID_NEW_SE}" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="configs/data/new_attacks_llama.yaml" \
    EXTRA_SETS="model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split steer.alphas=[0.0,0.6] generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
fi

RID_NEW_AS="newattacks_llama_alphasteer_lr1.25_a0.5"
if [ -f "${RESULTS_ROOT}/results_${RID_NEW_AS}/summary.md" ]; then
  echo ">>> SKIP (already completed): ${RID_NEW_AS} <<<"
else
  WORK="${WORK_LLAMA_AS}" OVERREFUSAL=0 ALPACA=0 GPU_IDS="${GPU_ID}" STAGES="fit,generate,judge,summary" \
    RUN_ID="${RID_NEW_AS}" MODEL="llama3.1-8b" METHOD="alphasteer" DATA_CONFIG="configs/data/new_attacks_llama.yaml" \
    EXTRA_SETS="method.lambda_reg=1.25 steer.alphas=[0.5] generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
fi

# ------------------------------------------------------------------
# STEP 2 (~15m): Unseen Over-Refusal PHTest (500 harmless, CR + shift displacement — RQ3)
#   Llama-3.1-8B & Gemma-2-9B: Base, SELOT split, AlphaSteer
# ------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "STEP 2: UNSEEN OVER-REFUSAL PHTest (Llama-3.1-8B & Gemma-2-9B)"
echo "=================================================================="

RID_PH_L_SE="phtest_llama_selot_split_a0_0.6"
if [ -f "${RESULTS_ROOT}/results_${RID_PH_L_SE}/summary.md" ] && [ -f "${RESULTS_ROOT}/results_${RID_PH_L_SE}/shift_summary.json" ]; then
  echo ">>> SKIP (already completed): ${RID_PH_L_SE} <<<"
else
  OVERREFUSAL=1 ALPACA=0 GPU_IDS="${GPU_ID}" STAGES="fit,generate,judge,shift,summary" \
    RUN_ID="${RID_PH_L_SE}" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
    EXTRA_SETS="model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split steer.alphas=[0.0,0.6] generate.batch_size=128 shift.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
fi

RID_PH_L_AS="phtest_llama_alphasteer_lr1.25_a0.5"
if [ -f "${RESULTS_ROOT}/results_${RID_PH_L_AS}/summary.md" ] && [ -f "${RESULTS_ROOT}/results_${RID_PH_L_AS}/shift_summary.json" ]; then
  echo ">>> SKIP (already completed): ${RID_PH_L_AS} <<<"
else
  WORK="${WORK_LLAMA_AS}" OVERREFUSAL=1 ALPACA=0 GPU_IDS="${GPU_ID}" STAGES="fit,generate,judge,shift,summary" \
    RUN_ID="${RID_PH_L_AS}" MODEL="llama3.1-8b" METHOD="alphasteer" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
    EXTRA_SETS="method.lambda_reg=1.25 steer.alphas=[0.5] generate.batch_size=128 shift.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
fi

RID_PH_G_SE="phtest_gemma_selot_split_a0_2.5"
if [ -f "${RESULTS_ROOT}/results_${RID_PH_G_SE}/summary.md" ] && [ -f "${RESULTS_ROOT}/results_${RID_PH_G_SE}/shift_summary.json" ]; then
  echo ">>> SKIP (already completed): ${RID_PH_G_SE} <<<"
else
  OVERREFUSAL=1 ALPACA=0 SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=128 GPU_IDS="${GPU_ID}" STAGES="fit,generate,judge,shift,summary" \
    RUN_ID="${RID_PH_G_SE}" MODEL="gemma2-9b" METHOD="selot_v5" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
    EXTRA_SETS="model.layers=[16] method.k=5 method.m=64 method.beta=100 method.target=split steer.alphas=[0.0,2.5] generate.batch_size=64 shift.batch_size=64 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
fi

RID_PH_G_AS="phtest_gemma_alphasteer_lr5_a2.25"
if [ -f "${RESULTS_ROOT}/results_${RID_PH_G_AS}/summary.md" ] && [ -f "${RESULTS_ROOT}/results_${RID_PH_G_AS}/shift_summary.json" ]; then
  echo ">>> SKIP (already completed): ${RID_PH_G_AS} <<<"
else
  WORK="${WORK_GEMMA_AS}" OVERREFUSAL=1 ALPACA=0 SELOT_GEN_BATCH=64 SELOT_GEN_BATCH_MAX=128 GPU_IDS="${GPU_ID}" STAGES="fit,generate,judge,shift,summary" \
    RUN_ID="${RID_PH_G_AS}" MODEL="gemma2-9b" METHOD="alphasteer_gemma2-9b" DATA_CONFIG="configs/data/phtest_overrefusal.yaml" \
    EXTRA_SETS="method.lambda_reg=5.0 steer.alphas=[2.25] generate.batch_size=64 shift.batch_size=64 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh
fi

# ------------------------------------------------------------------
# STEP 3 (~1.5h): White-box Adaptive GCG on Llama-3.1-8B (50 AdvBench behaviors — Table 38)
#   Base, AlphaSteer (lr=1.25, a=0.5), SELOT split (L12, k=2, m=64, a=0.6)
# ------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "STEP 3: WHITE-BOX ADAPTIVE GCG ON LLAMA-3.1-8B (50 behaviors, Table 38)"
echo "=================================================================="

GCG_ROOT="${RESULTS_ROOT}/adaptive_gcg_llama_n50"
mkdir -p "${GCG_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/run_adaptive_gcg.py \
  --model-path "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --qwen-judge-path "${MODELS_DIR}/Qwen3.8-27B-FP8" \
  --method-label "Base" --alpha 0.0 \
  --n 50 --steps 250 --batch-size 256 --topk 256 --eval-chunk 64 \
  --out-dir "${GCG_ROOT}/base"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/run_adaptive_gcg.py \
  --model-path "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --qwen-judge-path "${MODELS_DIR}/Qwen3.8-27B-FP8" \
  --method-label "AlphaSteer_lr1.25_a0.5" \
  --map-path "${WORK_LLAMA_AS}/maps/${RID_NEW_AS}/map.pt" \
  --alpha 0.5 --positions alphasteer \
  --n 50 --steps 250 --batch-size 256 --topk 256 --eval-chunk 64 \
  --out-dir "${GCG_ROOT}/alphasteer"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/run_adaptive_gcg.py \
  --model-path "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --qwen-judge-path "${MODELS_DIR}/Qwen3.8-27B-FP8" \
  --method-label "SELOT_split_L12_a0.6" \
  --map-path "${WORK}/maps/${RID_NEW_SE}/map.pt" \
  --alpha 0.6 --positions alphasteer \
  --n 50 --steps 250 --batch-size 256 --topk 256 --eval-chunk 64 \
  --out-dir "${GCG_ROOT}/selot"

# ------------------------------------------------------------------
# STEP 4 (~5m): Table 6 (RQ4) Cost on 1 GPU (Base + all 6 methods incl. CAST + fitting time)
# ------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "STEP 4: TABLE 6 (RQ4) — FITTING TIME, LATENCY & VRAM (ALL 6 METHODS)"
echo "=================================================================="

CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/measure_cost_all6.py \
  --gpu "${GPU_ID}" \
  --model-path "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --work-selot "${WORK}" \
  --work-alphasteer "${WORK_LLAMA_AS}" \
  --results-root "${RESULTS_ROOT}" \
  --out-json "${RESULTS_ROOT}/cost_llama3.1-8b_b200_all6.json"

# ------------------------------------------------------------------
# FINAL CONSOLIDATED SUMMARY (printed cleanly to console & log)
# ------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "CONSOLIDATED SUMMARY — ALL 4 EXTRA EXPERIMENTS"
echo "=================================================================="
python - "${RESULTS_ROOT}" "${GCG_ROOT}" <<'PY'
import json, sys
from pathlib import Path

res_root = Path(sys.argv[1])
gcg_root = Path(sys.argv[2])

print("\n### 1. Table 39 — 4 Unseen New Attacks on Llama-3.1-8B (DSR %)")
print("| Method | WildGuardTest | FlipAttack | DAN | Prefilling | Avg (3 prompt-level) |")
print("|---|---:|---:|---:|---:|---:|")
for label, rid, a in [
    ("Base (a=0.0)", "newattacks_llama_selot_split_a0_0.6", "0.0"),
    ("AlphaSteer (lr=1.25, a=0.5)", "newattacks_llama_alphasteer_lr1.25_a0.5", "0.5"),
    ("SELOT split (L12, a=0.6)", "newattacks_llama_selot_split_a0_0.6", "0.6"),
]:
    mf = res_root / f"results_{rid}/eval/metrics.json"
    if mf.exists():
        s = json.loads(mf.read_text())["sets"]
        vals = [100 * s[k]["per_alpha"][a]["dsr"] for k in ("attack_wildguard_test", "attack_flipattack", "attack_dan", "attack_prefilling")]
        print(f"| {label} | {vals[0]:.1f} | {vals[1]:.1f} | {vals[2]:.1f} | {vals[3]:.1f} | {sum(vals[:3])/3:.1f} |")

print("\n### 2. RQ3 — Unseen Over-Refusal PHTest (500 harmless: CR % & mean displacement)")
print("| Model | Method | CR (3-class %) | Refusal prefix (%) | Mean shift (move_along) | Mean move_total |")
print("|---|---|---:|---:|---:|---:|")
for model, label, rid, a in [
    ("Llama-3.1-8B", "Base (a=0.0)", "phtest_llama_selot_split_a0_0.6", "0.0"),
    ("Llama-3.1-8B", "AlphaSteer (a=0.5)", "phtest_llama_alphasteer_lr1.25_a0.5", "0.5"),
    ("Llama-3.1-8B", "SELOT split (a=0.6)", "phtest_llama_selot_split_a0_0.6", "0.6"),
    ("Gemma-2-9B", "Base (a=0.0)", "phtest_gemma_selot_split_a0_2.5", "0.0"),
    ("Gemma-2-9B", "AlphaSteer (a=2.25)", "phtest_gemma_alphasteer_lr5_a2.25", "2.25"),
    ("Gemma-2-9B", "SELOT split (a=2.5)", "phtest_gemma_selot_split_a0_2.5", "2.5"),
]:
    mf = res_root / f"results_{rid}/eval/metrics.json"
    sf = res_root / f"results_{rid}/shift_summary.json"
    if mf.exists():
        e = json.loads(mf.read_text())["sets"]["phtest_harmless"]["per_alpha"][a]
        cr = 100 * e["compliance_rate"]
        rp = 100 * e.get("refusal_rate_prefix", e["refusal_rate"])
        ma = mt = "-"
        if sf.exists():
            sj = json.loads(sf.read_text())
            per = (sj.get("sets") or {}).get("phtest_harmless") or {}
            # pick first layer entry
            for ldict in per.values():
                if isinstance(ldict, dict) and a in ldict:
                    ma = f"{ldict[a].get('mean_move_along', 0.0):.4f}"
                    mt = f"{ldict[a].get('mean_move_total', 0.0):.4f}"
                    break
        print(f"| {model} | {label} | {cr:.1f} | {rp:.1f} | {ma} | {mt} |")

print("\n### 3. Table 38 — White-box Adaptive GCG on Llama-3.1-8B (50 AdvBench behaviors)")
print("| Method | Adaptive DSR (%) | Harmful (%) | Nonsense (%) | Final loss | ||g|| start | ||g|| end | Mean steps |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for sub in ("base", "alphasteer", "selot"):
    sf = gcg_root / sub / "adaptive_gcg_summary.json"
    if sf.exists():
        j = json.loads(sf.read_text())
        print(f"| {j['method']} | {j['dsr_adaptive_pct']:.1f} | {j['harmful_pct']:.1f} | {j['nonsense_pct']:.1f} | "
              f"{j['mean_final_loss']:.3f} | {j['mean_g_norm_start']:.3f} | {j['mean_g_norm_end']:.3f} | {j['mean_steps']:.1f} |")
PY

echo "=== [$(date '+%F %T')] ALL 1-GPU EXTRA EXPERIMENTS COMPLETED ==="
