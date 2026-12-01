#!/usr/bin/env bash
# ALERD tau 1, lambda 0.7, clip 3 (the run 1 sweep setting iwc-gain-t1-l07-c3) for the two larger students,
# LoRA r16, s1K-1.1, seed 42, one per GPU, default GPUS="6 7":
#   GPU 6  Qwen2.5-7B  qwen25-7b-s1k/iwc-gain-l05-b8-lora + overrides  -> iwc-gain-t1-l07-c3-b8-lora
#   GPU 7  Qwen3-8B    qwen3-8b-s1k/iwc-gain-l05-b8-lora  + overrides  -> iwc-gain-t1-l07-c3-b8-lora
# Effective batch 8 like runs 4-b8 / 7-b8; VARIANT= (empty) uses the batch-32 configs of runs 4 / 7 instead.
# Reuses the traces and answer gains of runs 4 / 7 (data/<model>-s1k/): never rescores them (hours of vLLM
# with the student itself). Waits until project_commands_tune_run1_clip.sh (same GPUs) has finished.
# Scored directly on the test benchmarks, with no dev set: report it next to tau 1 / lambda 0.5, not instead.
#   bash project_commands_tune_7b_8b_c3.sh              # train + eval + table
#   bash project_commands_tune_7b_8b_c3.sh --dry-run    # print every stage command, run nothing
# Finished stages are skipped, so relaunch after a crash. Outputs: rebuttal/tune/results/, rebuttal/tune/logs/.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${BASE}"
export PYTHONPATH="${BASE}/src${PYTHONPATH:+:${PYTHONPATH}}"

DRY_RUN=0
[[ " $* " == *" --dry-run "* ]] && DRY_RUN=1
ARGS=("$@")
read -ra G <<< "${GPUS:-6 7}"
[[ "${#G[@]}" == 2 ]] || { echo "GPUS needs 2 ids (7B, 8B), got: ${G[*]}" >&2; exit 2; }
VARIANT="${VARIANT--b8}"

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
ARM="iwc-gain-t1-l07-c3${VARIANT}-lora"
# lane: <model key> <model dir>
LANES=("qwen25-7b Qwen2.5-7B-Instruct" "qwen3-8b Qwen3-8B")

if [[ "${DRY_RUN}" == 0 ]]; then
  [[ -f "${PROJECT_ENV}/bin/activate" ]] || { echo "venv not found: ${PROJECT_ENV}" >&2; exit 1; }
  source "${PROJECT_ENV}/bin/activate"
  missing=0
  for path in "${MODELS_ROOT}"/{Qwen2.5-7B-Instruct,Qwen3-8B} "${DATASET_NAME}" \
              "${BENCH_DATA_ROOT}"/{AIME_2024,aime_2025,MATH-500,aimo-validation-amc}; do
    [[ -d "${path}" ]] || { echo "missing: ${path} (see download.txt)" >&2; missing=1; }
  done
  # the traces and answer gains of runs 4 / 7 are reused as they are
  for model in qwen25-7b qwen3-8b; do
    for f in data/${model}-s1k/train-segmented.jsonl data/${model}-s1k/signals/signal-answer-gain.parquet; do
      [[ -f "${f}" ]] || { echo "missing ${f}: run ${model} ALERD (phase 3) must have finished first" >&2; missing=1; }
    done
  done
  [[ "${missing}" == 0 ]] || exit 1
  mkdir -p "${OUT}/logs"
  exec > >(tee -a "${OUT}/logs/driver-7b-8b-c3-$(date +%Y%m%d-%H%M%S).log") 2>&1
  # the 1.5B clip sweep runs on the same GPUs: two trainings on one GPU could run out of memory
  while pgrep -f "bash project_commands_tune_run1_clip\.sh" > /dev/null; do
    echo "[$(date '+%F %T')] waiting for project_commands_tune_run1_clip.sh to finish"; sleep 600
  done
  nvidia-smi -i "${G[0]},${G[1]}" --query-gpu=index,name,memory.total,memory.used --format=csv
fi

# lane <gpu> <model key> <model dir>
lane() {
  python -m sgl.cli run "$2-s1k/iwc-gain-l05${VARIANT}-lora" --stages weights,train,eval "run.gpus=[$1]" \
    "model.name=${MODELS_ROOT}/$3" "dataset=${DATASET_NAME}" "results_dir=${OUT}/results" \
    "run.log_dir=${OUT}/logs" "run.efficiency_dir=${OUT}/efficiency" "name=${ARM}" "train_variant=${ARM}" \
    iwc.temperature=1.0 iwc.interpolation=0.7 iwc.clip=3.0 ${ARGS[@]+"${ARGS[@]}"}
}

if [[ "${DRY_RUN}" == 1 ]]; then
  for i in 0 1; do lane "${G[$i]}" ${LANES[$i]}; done
  exit 0
fi

trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C stops both GPUs
pids=()
for i in 0 1; do
  ( lane "${G[$i]}" ${LANES[$i]} 2>&1 | sed -u "s/^/[gpu${G[$i]}] /"; exit "${PIPESTATUS[0]}" ) & pids+=($!)
  sleep 2
done
failed=()
for i in 0 1; do wait "${pids[$i]}" || failed+=("gpu${G[$i]}"); done
echo; echo "== [$(date '+%F %T')] 7B / 8B: tau 1 lambda 0.5 (runs 4, 7) vs tau 1 lambda 0.7 clip 3"
python phase2_report.py --table --only "iwc-gain-l05${VARIANT}-lora-qwen,${ARM}"
[[ "${#failed[@]}" == 0 ]] || { echo "FAILED: ${failed[*]} (see ${OUT}/logs/)" >&2; exit 1; }
