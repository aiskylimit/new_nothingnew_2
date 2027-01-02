#!/usr/bin/env bash
# PHUONG PHAP: self-play co trong tai la tri nho (src/referee.py). 11 lan chay chuan (du cac bo trong Bang 1) + 9 lan do thu, 1 seed, khong chay DiSPaT.
# GPU 0 va 1, moi GPU toi da 6 viec cung luc. Chay lai dung lenh cu: viec da xong duoc bo qua. Dung job: bash ./stop.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${GPUS:=0 1}"
: "${SLOTS:=6}"          # toi da 6 viec moi GPU, tu bot neu thieu bo nho
: "${MIN_FREE_MB:=80000}"
: "${DATASETS:=}"        # trong = moi bo trong luoi; hoac ten: "ecoli vifd"
AROT_BASE="${AROT_BASE:-/mnt/local/${PROJECT_NAME:-aiskylimit_new_nothingnew_2}/arot}"
PY="${AROT_VENV:-/mnt/local/uvenvs/arot}/bin/python"
[ -x "$PY" ] || { echo "ERROR: khong co moi truong $PY. Chay job '#i arot.txt' truoc."; exit 1; }
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT || true
export GPUS SLOTS DATASETS
export AROT_CHILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 WANDB_DISABLED=true WANDB_MODE=disabled
export HF_HOME="$AROT_BASE/.cache/huggingface" XDG_CACHE_HOME="$AROT_BASE/.cache" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPEN_TOKENS="${OPEN_TOKENS:-120000}"
O="$AROT_BASE/output/referee" W="$AROT_BASE/work/main" LOG="$AROT_BASE/output/arot.log"
mkdir -p "$O"
exec 8> "$O/run.lock"
flock -n 8 || { echo "Dang co lenh khac chay referee"; exit 3; }
[ -f "$O/.moi" ] || { mv -f "$LOG" "$LOG.truoc" 2>/dev/null || true; : > "$O/.moi"; }   # log moi cho lan chay nay, log cu giu o arot.log.truoc
exec > >(tee -a "$LOG" 8>&-) 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] ===== referee | GPU $GPUS | $SLOTS viec moi GPU ====="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,power.draw --format=csv || true
bad=0
for d in ecoli vifd seismic lymphography; do
  [ -z "$DATASETS" ] || [[ " $DATASETS " == *" $d "* ]] || continue
  [ -s "$W/runs/$d/seed42/sft/models/anollm_lr5e-05_standard_smolLM360_test/model.safetensors" ] || { echo "ERROR: thieu model SFT cua $d"; bad=1; }
done
for d in ecoli vifd seismic lymphography fakejob 20news-0 20news-1; do [ -d "$AROT_BASE/work/dataset/$d" ] || { echo "ERROR: thieu du lieu $AROT_BASE/work/dataset/$d"; bad=1; }; done
[ -e "$W/HuggingFaceTB/SmolLM-360M" ] || { mkdir -p "$W/HuggingFaceTB"; ln -sfn "$AROT_BASE/models/SmolLM-360M" "$W/HuggingFaceTB/SmolLM-360M"; }
[ -s "$W/HuggingFaceTB/SmolLM-360M/model.safetensors" ] || { echo "ERROR: thieu model goc SmolLM-360M"; bad=1; }
[ "$bad" = 0 ] || { ls "$W/runs" "$AROT_BASE/work/dataset" 2>/dev/null || true; exit 1; }
for g in $GPUS; do
  free="$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  [ "$free" -ge "$MIN_FREE_MB" ] || { echo "ERROR: GPU $g chi con $free MiB trong, can $MIN_FREE_MB:"; nvidia-smi -i "$g" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true; exit 1; }
done
"$PY" src/referee_run.py "$AROT_BASE" 8>&- & CHILD=$!
trap 'kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; exit 143' TERM INT
rc=0; wait "$CHILD" || rc=$?
exit $rc
