#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
source /mnt/local/uvenvs/na27/bin/activate || exit 0
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
RID=${1:-r1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_NO_DOWNLOAD=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_LANES=7,7 LP_BASE=$ROOT OUT=$ROOT/out/$RID LP_STOP_H=${LP_STOP_H:-19}
mkdir -p "$OUT/logs" "$ROOT/code"
D=$ROOT/code/$(cat *.py *.sh | sha256sum | cut -c1-12)
[ -d "$D" ] || { rm -rf "$D.tmp"; mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp"/ && mv "$D.tmp" "$D"; }
L=$OUT/logs/main.log
setsid nohup flock -n -o "$ROOT/run.lock" bash "$D/pipeline.sh" >> "$L" 2>&1 < /dev/null &
sleep "${WATCH_S:-45}"
tail -n 60 "$L"
exit 0
