#!/usr/bin/env bash
# Qwen3-8B ALERD tuning around iwc-gain-t1-l07-c3-b8-lora (tau 1, lambda 0.7, clip 3: p@1 47.56 / p@3 55.90
# batch 8; run 7, tau 1 lambda 0.5 clip 2, batch 32: 46.24 / 55.88), LoRA r16, eff. batch 32 (like run 7), s1K-1.1, seed 42, one arm per GPU:
#   GPU 6  iwc-gain-t1-l07-c4-lora    tau 1, lambda 0.7,  clip 4   only the outlier steps (|z| > 3) change
#   GPU 7  iwc-gain-t1-l085-c3-lora   tau 1, lambda 0.85, clip 3   less uniform floor, same weight shape
# Weight of a step: exp(clip(z, +-c) / tau), normalized to mean 1 per token, then (1 - lambda) + lambda * w.
# Reuses the traces and answer gains of run 7 (data/qwen3-8b-s1k/): never rescores them. The two arms write
# different train-<arm>.jsonl files of the same data dir, so they run side by side.
# Scored directly on the test benchmarks, with no dev set: report it next to tau 1 / lambda 0.5, not instead.
#   bash project_commands_tune_8b.sh              # train + eval + table
#   bash project_commands_tune_8b.sh --dry-run    # print every stage command, run nothing
# Finished stages are skipped, so relaunch after a crash. Outputs: rebuttal/tune/results/, rebuttal/tune/logs/.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${BASE}"
export PYTHONPATH="${BASE}/src${PYTHONPATH:+:${PYTHONPATH}}"

DRY_RUN=0
[[ " $* " == *" --dry-run "* ]] && DRY_RUN=1
ARGS=("$@")
read -ra G <<< "${GPUS:-6 7}"
[[ "${#G[@]}" == 2 ]] || { echo "GPUS needs 2 ids, got: ${G[*]}" >&2; exit 2; }

# Offline server: no HF Hub access, load from local mirrors (see download.txt).
PROJECT_ENV="${PROJECT_ENV:-/mnt/local/uvenvs/spectral_guided_learning}"
LOCAL_DATA_ROOT="${LOCAL_DATA_ROOT:-/mnt/local/_data/aiskylimit_new_nothingnew_2}"
export BENCH_DATA_ROOT="${BENCH_DATA_ROOT:-${LOCAL_DATA_ROOT}}"
DATASET_NAME="${DATASET_NAME:-${LOCAL_DATA_ROOT}/s1K-1.1}"
MODELS_ROOT="${LOCAL_MODELS_ROOT:-/mnt/local/_models/aiskylimit_new_nothingnew_2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 FLASHINFER_NO_DOWNLOAD=1
export WANDB_DISABLED=true WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false

OUT=rebuttal/tune
# arm: <name> <tau> <lambda> <clip>, one per GPU in GPUS order
ARMS=("iwc-gain-t1-l07-c4-lora 1.0 0.7 4.0" "iwc-gain-t1-l085-c3-lora 1.0 0.85 3.0")

if [[ "${DRY_RUN}" == 0 ]]; then
  [[ -f "${PROJECT_ENV}/bin/activate" ]] || { echo "venv not found: ${PROJECT_ENV}" >&2; exit 1; }
  source "${PROJECT_ENV}/bin/activate"
  missing=0
  for path in "${MODELS_ROOT}/Qwen3-8B" "${DATASET_NAME}" \
              "${BENCH_DATA_ROOT}"/{AIME_2024,aime_2025,MATH-500,aimo-validation-amc}; do
    [[ -d "${path}" ]] || { echo "missing: ${path} (see download.txt)" >&2; missing=1; }
  done
  for f in data/qwen3-8b-s1k/train-segmented.jsonl data/qwen3-8b-s1k/signals/signal-answer-gain.parquet; do
    [[ -f "${f}" ]] || { echo "missing ${f}: run 7 (Qwen3-8B ALERD, phase 3) must have finished first" >&2; missing=1; }
  done
  [[ "${missing}" == 0 ]] || exit 1
  mkdir -p "${OUT}/logs"
  exec > >(tee -a "${OUT}/logs/driver-8b-$(date +%Y%m%d-%H%M%S).log") 2>&1
  # earlier sweeps on the same GPUs: two trainings on one GPU could run out of memory
  while pgrep -f "bash project_commands_tune_(run1_clip|run1_mild|7b_8b_c3)\.sh" > /dev/null; do
    echo "[$(date '+%F %T')] waiting for an earlier tuning script on these GPUs to finish"; sleep 600
  done
  nvidia-smi -i "${G[0]},${G[1]}" --query-gpu=index,name,memory.total,memory.used --format=csv
fi

# lane <gpu> <name> <tau> <lambda> <clip>
lane() {
  python -m sgl.cli run qwen3-8b-s1k/iwc-gain-l05-lora --stages weights,train,eval "run.gpus=[$1]" \
    "model.name=${MODELS_ROOT}/Qwen3-8B" "dataset=${DATASET_NAME}" "results_dir=${OUT}/results" \
    "run.log_dir=${OUT}/logs" "run.efficiency_dir=${OUT}/efficiency" "name=$2" "train_variant=$2" \
    "iwc.temperature=$3" "iwc.interpolation=$4" "iwc.clip=$5" ${ARGS[@]+"${ARGS[@]}"}
}

if [[ "${DRY_RUN}" == 1 ]]; then
  for i in 0 1; do lane "${G[$i]}" ${ARMS[$i]}; done
  exit 0
fi

trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C stops both GPUs
pids=()
for i in 0 1; do
  echo "[$(date '+%F %T')] start ${ARMS[$i]} on GPU ${G[$i]}"
  ( lane "${G[$i]}" ${ARMS[$i]} 2>&1 | sed -u "s/^/[gpu${G[$i]}] /"; exit "${PIPESTATUS[0]}" ) & pids+=($!)
  sleep 2
done
failed=()
for i in 0 1; do wait "${pids[$i]}" || failed+=("gpu${G[$i]}"); done
echo; echo "== [$(date '+%F %T')] Qwen3-8B: tau 1 lambda 0.5 (run 7, 7-b8) vs the tuned arms"
python phase2_report.py --table --only "iwc-gain-l05-lora-qwen3-8b,iwc-gain-l05-b8-lora-qwen3-8b,c3-b8-lora-qwen3-8b,iwc-gain-t1-l07-c4-lora-qwen3-8b,iwc-gain-t1-l085-c3-lora-qwen3-8b"
[[ "${#failed[@]}" == 0 ]] || { echo "FAILED: ${failed[*]} (see ${OUT}/logs/)" >&2; exit 1; }
