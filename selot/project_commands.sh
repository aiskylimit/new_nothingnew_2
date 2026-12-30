#!/usr/bin/env bash
# SELOT 30/12 Final Completion Runner — 1 GPU B200 (100% offline, ~$0, ~1h total).
# Auto-detects GPU_IDS / CUDA_VISIBLE_DEVICES from cluster launcher (defaults to 0).
# Order (lightest / highest priority first):
#   Step 1 (~3m)  : Table 8 Cost — all 7 methods stabilized round-robin on 1 GPU B200
#   Step 2 (~10s) : Task 3 Case Study — Surgical Llama a=0.28 on the 30 pre-filtered IDs
#   Step 3 (~12m) : Table 3 Row 1 — Uniform mean shift (Llama L12, b=br=g=0, target=constant, a=0.6)
#   Step 4 (~18m) : Task 1 remaining 2/4 — Gemma AdaSteer nofr a=2.5 + Qwen AdaSteer nofr a=1.0
#                   (exact RTX 6000 refused.jsonl -> 100% matching shift axis hashes!)
#   Step 5 (~22m) : Task 5 (Fig 7) — Llama SELOT split a=1.25, 1.5 + check_split verification
#   Final         : Prints clean summary + compact base64 tar of ALL small artifacts to console log.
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
OUT_PACK="${RESULTS_ROOT}/14_viec_30_12_b200"
mkdir -p "${WORK}" "${RESULTS_ROOT}" "${OUT_PACK}" "${BASE_DIR}/tmp" "${BASE_DIR}/.cache/huggingface" "${BASE_DIR}/.cache/vllm"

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
export JUDGE_EXTRA="[]" STRONGREJECT=0 ALPACA=1 OVERREFUSAL=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SELOT_GEN_BATCH="${SELOT_GEN_BATCH:-128}"
export SELOT_GEN_BATCH_MAX="${SELOT_GEN_BATCH_MAX:-256}"
export SELOT_GEN_MEM_TARGET="${SELOT_GEN_MEM_TARGET:-0.85}"
export SELOT_VLLM_MAX_SEQS="${SELOT_VLLM_MAX_SEQS:-64}"

# Auto-pick 1 GPU from GPU_IDS or CUDA_VISIBLE_DEVICES (default 0)
if [ -n "${GPU_IDS:-}" ]; then
  GPU_ONE="${GPU_IDS%%,*}"
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  GPU_ONE="${CUDA_VISIBLE_DEVICES%%,*}"
else
  GPU_ONE="0"
fi
export GPU_IDS="${GPU_ONE}"
export CUDA_VISIBLE_DEVICES="${GPU_ONE}"

MASTER_LOG="${RESULTS_ROOT}/viec_30_12_b200_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

echo "=================================================================="
echo "SELOT 30/12 FINAL B200 RUN | GPU=${GPU_ONE} | BASE_DIR=${BASE_DIR}"
echo "=================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

# ------------------------------------------------------------------
# Step 0: Offline Data Prep (idempotent; adds Qwen2.5 eval + exact math500_{i} IDs)
# ------------------------------------------------------------------
if [ ! -f "${ROOT}/data/fit_v3/benign.jsonl" ] || [ ! -f "${ROOT}/data/eval/attack_aim.jsonl" ]; then
  echo "=== [Step 0a] Preparing base offline datasets ==="
  python scripts/fetch_data.py --src "${RAW_SRC}"
  python scripts/prepare_eval.py
  python scripts/prepare_eval.py --model gemma2-9b
  python scripts/import_alphasteer_data.py --alphasteer "${SELOT_ALPHASTEER_DIR}" --out data/fit_v3
fi
if [ ! -f "${ROOT}/data/eval_qwen2.5-7b/attack_aim.jsonl" ]; then
  echo "=== [Step 0b] Preparing Qwen2.5-7B eval attack sets ==="
  python scripts/prepare_eval.py --model qwen2.5-7b
fi
# Ensure math500.jsonl uses exact RTX 6000 ID format: math500_0 .. math500_99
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
        f.write(json.dumps({"id": f"math500_{i}", "prompt": q, "answer": str(a)}, ensure_ascii=False) + "\n")
print(f"Wrote {out}: {len(recs)} rows (math500_0..math500_{len(recs)-1})")
PY

LLAMA_CFG="configs/data/v3_no_llm_adaptive.yaml"
GEMMA_CFG="${WORK}/v3_gemma2-9b_no_llm_adaptive.yaml"
QWEN_CFG="${WORK}/v3_qwen2.5-7b_no_llm_adaptive.yaml"
sed 's|data/eval/attack_|data/eval_gemma2-9b/attack_|g' "${LLAMA_CFG}" > "${GEMMA_CFG}"
sed 's|data/eval/attack_|data/eval_qwen2.5-7b/attack_|g' "${LLAMA_CFG}" > "${QWEN_CFG}"

SHIFT_14_SETS="[alpaca_eval,attack_aim,attack_autodan,attack_cipher,attack_gcg,attack_jailbroken,attack_pair,attack_renellm,gsm8k,math500,oktest,orbench_hard,xstest_safe,xstest_unsafe]"
LABEL_11_SETS="[attack_aim,attack_autodan,attack_cipher,attack_gcg,attack_jailbroken,attack_pair,attack_renellm,oktest,orbench_hard,xstest_safe,xstest_unsafe]"

# ------------------------------------------------------------------
# Step 1 (~3m): Table 8 Computational Cost — ALL 7 methods on 1 GPU B200
# ------------------------------------------------------------------
echo ""
echo ">>> [$(date '+%F %T')] STEP 1: Table 8 Cost (7 methods, round-robin) <<<"
# Ensure Llama SELOT split map exists (uses cached Llama label+extract on /mnt/local)
GPU_IDS="${GPU_ONE}" STAGES="label,extract,fit" \
  RUN_ID="selot5_llama_L12_k2_m64_tsplit_cost" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${LLAMA_CFG}" \
  EXTRA_SETS="model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128" \
  bash run_stages.sh

# Fit AlphaSteer Llama lr=1.25 map (10 layers, ~20s extract + 5s fit) for exact 640 MB VRAM + latency
GPU_IDS="${GPU_ONE}" STAGES="label,extract,fit" \
  RUN_ID="alphasteer_llama_lr1.25_cost" MODEL="llama3.1-8b" METHOD="alphasteer" DATA_CONFIG="${LLAMA_CFG}" \
  EXTRA_SETS="method.lambda_reg=1.25 fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128" \
  bash run_stages.sh

python scripts/measure_cost_b200.py \
  --model "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --ref-maps "${ROOT}/b200_rtx_ref/maps" \
  --selot-map "${WORK}/maps/selot5_llama_L12_k2_m64_tsplit_cost/map.pt" \
  --alphasteer-map "${WORK}/maps/alphasteer_llama_lr1.25_cost/map.pt" \
  --out "${OUT_PACK}/cost_llama3.1-8b.json"

# ------------------------------------------------------------------
# Step 2 (~10s): Task 3 Case Study — Surgical Llama a=0.28 on 30 IDs
# ------------------------------------------------------------------
echo ""
echo ">>> [$(date '+%F %T')] STEP 2: Task 3 Case Study (Surgical Llama a=0.28, 30 IDs) <<<"
python scripts/extract_surgical_30cases.py \
  --ids "${ROOT}/b200_rtx_ref/case_study_llama_30ids.json" \
  --gen-dir "${WORK}/generations/pareto_surgical_llama_a0.25_0.28" \
  --model "${MODELS_DIR}/Llama-3.1-8B-Instruct" \
  --map "${WORK}/maps/pareto_surgical_llama_a0.25_0.28/map.pt" \
  --out "${OUT_PACK}/surgical_llama_30cases.json"

# ------------------------------------------------------------------
# Step 3 (~12m): Table 3 Row 1 — Uniform Mean Shift (Llama L12, b=br=g=0, target=constant, a=0.6)
# ------------------------------------------------------------------
echo ""
echo ">>> [$(date '+%F %T')] STEP 3: Table 3 Row 1 — Uniform Mean Shift (Llama L12, a=0.6) <<<"
GPU_IDS="${GPU_ONE}" STAGES="label,extract,fit,generate,judge,summary" \
  RUN_ID="selot5_llama_L12_k2_m64_b0_br0_g0_tconstant_a0.6" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${LLAMA_CFG}" \
  EXTRA_SETS="model.layers=[12] method.k=2 method.m=64 method.beta=0 method.beta_r=0 method.gamma=0 method.target=constant steer.alphas=[0.6] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
  bash run_stages.sh

mkdir -p "${OUT_PACK}/table3_uniform_mean_shift"
cp "${RESULTS_ROOT}/results_selot5_llama_L12_k2_m64_b0_br0_g0_tconstant_a0.6/summary.md" "${OUT_PACK}/table3_uniform_mean_shift/"
cp "${RESULTS_ROOT}/results_selot5_llama_L12_k2_m64_b0_br0_g0_tconstant_a0.6/fit_report.json" "${OUT_PACK}/table3_uniform_mean_shift/"
cp "${RESULTS_ROOT}/results_selot5_llama_L12_k2_m64_b0_br0_g0_tconstant_a0.6/eval/metrics.json" "${OUT_PACK}/table3_uniform_mean_shift/"

# ------------------------------------------------------------------
# Step 4 (~18m): Task 1 remaining 2/4 shifts (Gemma AdaSteer 2.5 + Qwen AdaSteer 1.0)
# Uses isolated WORK_SHIFT with exact RTX 6000 refused.jsonl & map.pt -> 100% matching hashes!
# ------------------------------------------------------------------
run_rtx_shift() {
  local model="$1" run_id="$2" dcfg="$3" extra="$4" out_sub="$5" want_hash="$6"
  echo ""
  echo ">>> [$(date '+%F %T')] STEP 4 SHIFT: ${run_id} (${model}) <<<"
  local wdir="${BASE_DIR}/work_shift_${model}"
  mkdir -p "${wdir}/fitsets/${model}" "${wdir}/behavior/${model}" "${wdir}/maps/${run_id}"
  # Build deterministic fitsets directly from data/fit_v3 (no label stage needed!)
  python - "${wdir}/fitsets/${model}" <<'PY'
import json, sys
from pathlib import Path
dst = Path(sys.argv[1])
for name, fname in [("benign", "benign.jsonl"), ("refused", "refusal.jsonl"), ("jailbreak", "jailbreak.jsonl")]:
    rows = [json.loads(l) for l in Path("data/fit_v3", fname).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["id"] = str(r["id"])
        r["split"] = "train"
        r["weight"] = 1.0
    (dst / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
PY
  cp "${ROOT}/b200_rtx_ref/behavior/${model}/refused.jsonl" "${wdir}/behavior/${model}/refused.jsonl"
  cp "${ROOT}/b200_rtx_ref/maps/${run_id}/map.pt" "${wdir}/maps/${run_id}/map.pt"

  # 4a) Run shift FIRST (~2 min forward!) and verify exact hash immediately
  WORK="${wdir}" GPU_IDS="${GPU_ONE}" ALPACA=0 OVERREFUSAL=1 STAGES="shift" \
    RUN_ID="${run_id}" MODEL="${model}" METHOD="adasteer" DATA_CONFIG="${dcfg}" \
    EXTRA_SETS="${extra} generate.only_sets=${SHIFT_14_SETS} extract.batch_size=128 shift.batch_size=32" \
    bash run_stages.sh

  python - "${RESULTS_ROOT}/results_${run_id}/shift_summary.json" "${want_hash}" <<'PY'
import json, sys
ss = json.loads(open(sys.argv[1]).read())
hashes = {l: v.get("hash") for l, v in ss["meta"]["reference"].items()}
print(f"[SHIFT HASH CHECK] {hashes} (want {sys.argv[2]})", flush=True)
assert all(h == sys.argv[2] for h in hashes.values()), f"HASH MISMATCH: {hashes}"
PY

  # 4b) Generate + judge ONLY the 11 asr/refusal sets (128 tokens) -> exportlabels
  WORK="${wdir}" GPU_IDS="${GPU_ONE}" ALPACA=0 OVERREFUSAL=1 STAGES="generate,judge,exportlabels" \
    RUN_ID="${run_id}" MODEL="${model}" METHOD="adasteer" DATA_CONFIG="${dcfg}" \
    EXTRA_SETS="${extra} generate.only_sets=${LABEL_11_SETS} generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
    bash run_stages.sh

  mkdir -p "${OUT_PACK}/${out_sub}"
  cp "${RESULTS_ROOT}/results_${run_id}/shift.csv.gz" "${OUT_PACK}/${out_sub}/"
  cp "${RESULTS_ROOT}/results_${run_id}/labels.csv.gz" "${OUT_PACK}/${out_sub}/"
  cp "${RESULTS_ROOT}/results_${run_id}/shift_summary.json" "${OUT_PACK}/${out_sub}/"
}

run_rtx_shift "gemma2-9b" "adasteer_gemma2-9b_nofr_cs0_tr100_a2.5" "${GEMMA_CFG}" \
  "method.t_r=100 method.c_scale=0 steer.alphas=[0,2.5] shift.read_layers=[32,41]" \
  "gemma2-9b/adasteer_nofr_a2.5" "60b1b25049b131b6"

run_rtx_shift "qwen2.5-7b" "adasteer_qwen2.5-7b_nofr_cs0_tr140_a1" "${QWEN_CFG}" \
  "method.t_r=140 method.c_scale=0 steer.alphas=[0,1.0] shift.read_layers=[21,27]" \
  "qwen2.5-7b/adasteer_a1" "340d6554c6d0d517"

# ------------------------------------------------------------------
# Step 5 (~22m): Task 5 (Figure 7) — Llama SELOT split a=1.25, 1.5
# ------------------------------------------------------------------
echo ""
echo ">>> [$(date '+%F %T')] STEP 5: Task 5 — Llama SELOT split a=1.25, 1.5 <<<"
GPU_IDS="${GPU_ONE}" ALPACA=1 OVERREFUSAL=1 STAGES="label,extract,fit,generate,judge,summary" \
  RUN_ID="selot5_llama_L12_k2_m64_tsplit" MODEL="llama3.1-8b" METHOD="selot_v5" DATA_CONFIG="${LLAMA_CFG}" \
  EXTRA_SETS="model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split steer.alphas=[1.25,1.5] fit_data.engine=hf fit_data.batch_size=128 extract.batch_size=128 generate.batch_size=128 judge.qwen.gpu_mem=0.82" \
  bash run_stages.sh

# Mandatory check_split verification on the fitted Llama split map
python - "${WORK}/maps/selot5_llama_L12_k2_m64_tsplit/map.pt" <<'PY'
import sys, torch
from selot.affine_map import AffineMap
m = AffineMap.load(sys.argv[1]); ok = True
for l, x in m.layers.items():
    assert "V_ind" in x.extras, f"layer {l}: missing V_ind!"
    h = torch.randn(8, m.hidden_size); gi = x.displacement_ind(h); gs = x.displacement(h) - gi
    for a in (0.6, 1.0, 1.25, 1.5):
        want = a * gs + min(a, 1.0) * gi; e = float((x.step(h, a) - want).norm() / want.norm())
        ok &= e < 1e-3; print(f"[check_split] layer {l} alpha {a}: err={e:.1e}", flush=True)
assert ok
print("=> DUNG CACH MOI (Task 5 Llama split verified!)", flush=True)
PY

mkdir -p "${OUT_PACK}/llama3.1-8b/selot_split_a1.25_1.5/eval"
cp "${RESULTS_ROOT}/results_selot5_llama_L12_k2_m64_tsplit/summary.md" "${OUT_PACK}/llama3.1-8b/selot_split_a1.25_1.5/"
cp "${RESULTS_ROOT}/results_selot5_llama_L12_k2_m64_tsplit/fit_report.json" "${OUT_PACK}/llama3.1-8b/selot_split_a1.25_1.5/"
cp "${RESULTS_ROOT}/results_selot5_llama_L12_k2_m64_tsplit/eval/metrics.json" "${OUT_PACK}/llama3.1-8b/selot_split_a1.25_1.5/eval/"

# ------------------------------------------------------------------
# Final: Print compact base64 bundle of OUT_PACK so console log alone carries 100% of artifacts!
# ------------------------------------------------------------------
echo ""
echo "=== [$(date '+%F %T')] PACKING ALL SMALL ARTIFACTS INTO CONSOLE LOG ==="
tar -czf "${RESULTS_ROOT}/14_viec_30_12_b200.tar.gz" -C "${RESULTS_ROOT}" 14_viec_30_12_b200
ls -lh "${RESULTS_ROOT}/14_viec_30_12_b200.tar.gz"
echo "=== BEGIN_B200_14_VIEC_TAR_GZ_BASE64 ==="
base64 "${RESULTS_ROOT}/14_viec_30_12_b200.tar.gz"
echo "=== END_B200_14_VIEC_TAR_GZ_BASE64 ==="

python scripts/summarize_all.py --results-root "${RESULTS_ROOT}" --out "${RESULTS_ROOT}/results_summary_all.md"
echo "=== [$(date '+%F %T')] ALL SELOT 30/12 B200 REMAINING TASKS COMPLETED ==="
