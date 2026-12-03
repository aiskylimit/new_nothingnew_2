#!/usr/bin/env bash
# Run 1 sweep, narrow grid (1.5B student, s1K-1.1, seed 42): four ALERD settings one step from the paper's
# tau 1, lambda 0.5 (project_commands_tune_run1.sh went as far as tau 2 / lambda 1.0). The arms are dealt
# over the GPUs in turn and each GPU runs its arms one after the other; with the default GPUS="6 7":
#   GPU 6  tau 0.75, lambda 0.5   iwc-gain-t075-l05,  then  tau 1, lambda 0.4   iwc-gain-t1-l04
#   GPU 7  tau 1.5,  lambda 0.5   iwc-gain-t15-l05,   then  tau 1, lambda 0.6   iwc-gain-t1-l06
# A failed arm does not stop the next one on its GPU. At the end it prints the table of every run 1 setting.
# Already run: tau 1 lambda 0.5 (paper), tau 0.5 / 2 lambda 0.5, tau 1 lambda 0.3 / 0.7, tau 2 lambda 1.0.
# GPU usage is NOT checked: make sure the GPUs are free.
# A sensitivity sweep scored directly on the test benchmarks, with no dev set: report all of them, and keep
# tau 1 lambda 0.5 (the paper's, fixed beforehand) as the headline number.
#   bash project_commands_tune_run1_mild.sh              # train + eval + table
#   bash project_commands_tune_run1_mild.sh --dry-run    # print every stage command, run nothing
#   GPUS="6 7" (default; 1 to 4 ids). Finished stages are skipped, so relaunch after a crash.
# Outputs: rebuttal/tune/results/, rebuttal/tune/logs/.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${BASE}"
export PYTHONPATH="${BASE}/src${PYTHONPATH:+:${PYTHONPATH}}"

DRY_RUN=0
[[ " $* " == *" --dry-run "* ]] && DRY_RUN=1
ARGS=("$@")
read -ra G <<< "${GPUS:-6 7}"
[[ "${#G[@]}" -ge 1 && "${#G[@]}" -le 4 ]] || { echo "GPUS needs 1 to 4 ids, got: ${G[*]}" >&2; exit 2; }

# Offline server: no HF Hub access, load from local mirrors (see download.txt).
PROJECT_ENV="${PROJECT_ENV:-/mnt/local/uvenvs/spectral_guided_learning}"
LOCAL_DATA_ROOT="${LOCAL_DATA_ROOT:-/mnt/local/_data/aiskylimit_new_nothingnew_2}"
export BENCH_DATA_ROOT="${BENCH_DATA_ROOT:-${LOCAL_DATA_ROOT}}"
DATASET_NAME="${DATASET_NAME:-${LOCAL_DATA_ROOT}/s1K-1.1}"
MODEL_PATH="${LOCAL_MODELS_ROOT:-/mnt/local/_models/aiskylimit_new_nothingnew_2}/DeepSeek-R1-Distill-Qwen-1.5B"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 FLASHINFER_NO_DOWNLOAD=1
export WANDB_DISABLED=true WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false

OUT=rebuttal/tune
CONFIG=r1-qwen-1.5b-s1k/iwc-gain-l05

if [[ "${DRY_RUN}" == 0 ]]; then
  [[ -f "${PROJECT_ENV}/bin/activate" ]] || { echo "venv not found: ${PROJECT_ENV}" >&2; exit 1; }
  source "${PROJECT_ENV}/bin/activate"
  missing=0
  for path in "${MODEL_PATH}" "${DATASET_NAME}" "${BENCH_DATA_ROOT}"/{AIME_2024,aime_2025,MATH-500,aimo-validation-amc}; do
    [[ -d "${path}" ]] || { echo "missing: ${path} (see download.txt)" >&2; missing=1; }
  done
  [[ "${missing}" == 0 ]] || exit 1
  mkdir -p "${OUT}/logs"
  exec > >(tee -a "${OUT}/logs/driver-run1-mild-$(date +%Y%m%d-%H%M%S).log") 2>&1
  nvidia-smi -i "$(IFS=,; echo "${G[*]}")" --query-gpu=index,name,memory.total,memory.used --format=csv
fi

# sgl_run <gpu> <stages> [overrides]
sgl_run() {
  local gpu="$1" stages="$2"
  python -m sgl.cli run "${CONFIG}" --stages "${stages}" "run.gpus=[${gpu}]" "model.name=${MODEL_PATH}" \
    "dataset=${DATASET_NAME}" "results_dir=${OUT}/results" "run.log_dir=${OUT}/logs" \
    "run.efficiency_dir=${OUT}/efficiency" "${@:3}" ${ARGS[@]+"${ARGS[@]}"}
}

# arm <gpu> <arm> <tau> <lambda>
arm() {
  sgl_run "$1" weights,train,eval "name=$2" "train_variant=$2" "iwc.temperature=$3" "iwc.interpolation=$4"
}

job0() { arm "$1" iwc-gain-t075-l05 0.75 0.5; }
job1() { arm "$1" iwc-gain-t15-l05 1.5 0.5; }
job2() { arm "$1" iwc-gain-t1-l04 1.0 0.4; }
job3() { arm "$1" iwc-gain-t1-l06 1.0 0.6; }

# the traces and answer gains of run 1 are reused as they are: never rescore them here (about 7 h of vLLM)
for f in data/r1-qwen-1.5b-s1k/train-segmented.jsonl data/r1-qwen-1.5b-s1k/signals/signal-answer-gain.parquet; do
  [[ -f "${f}" || "${DRY_RUN}" == 1 ]] || { echo "missing ${f}: run 1 must have finished first" >&2; exit 1; }
done

N=${#G[@]}
# queue <slot>: the arms slot, slot+N, ... one after the other on GPU G[slot]; prints the failed ones last
queue() {
  local slot="$1" i bad=()
  for ((i = slot; i < 4; i += N)); do
    echo "[$(date '+%F %T')] gpu${G[$slot]}: start job${i}"
    ( set -e; "job${i}" "${G[$slot]}" ) || bad+=("job${i}")
  done
  [[ "${#bad[@]}" == 0 ]] || { echo "FAILED on gpu${G[$slot]}: ${bad[*]}"; return 1; }
}

if [[ "${DRY_RUN}" == 1 ]]; then
  for ((slot = 0; slot < N; slot++)); do queue "${slot}"; done
  exit 0
fi

trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C stops every GPU
pids=()
for ((slot = 0; slot < N; slot++)); do
  ( queue "${slot}" 2>&1 | sed -u "s/^/[gpu${G[$slot]}] /"; exit "${PIPESTATUS[0]}" ) & pids+=($!)
done
failed=()
for ((slot = 0; slot < N; slot++)); do wait "${pids[$slot]}" || failed+=("gpu${G[$slot]}"); done
echo; echo "== [$(date '+%F %T')] run 1 sweep, all settings (both grids)"
python scripts/report_run1.py
echo; python phase2_report.py --table --only iwc-gain-l05-r1-qwen-1.5b-s1k,iwc-gain-t
[[ "${#failed[@]}" == 0 ]] || { echo "FAILED: ${failed[*]} (see ${OUT}/logs/)" >&2; exit 1; }
