#!/usr/bin/env bash
# one job behind the shared lock, and the copy loop for its small files
set -uo pipefail
cd "$(dirname "$0")"
R=${1:?run id}; ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_NO_DOWNLOAD=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 USE_HUB_KERNELS=NO
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT LP_OUT=$ROOT/out/$R PACK=$ROOT/out/pack/$R
ls -d /mnt/local/uvenvs/na27 "$ROOT"/models/ouro*
D=$ROOT/code/$R-$(cat ./*.py ./*.sh | sha256sum | cut -c1-12)
[ -d "$D" ] || { mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp/" && mv "$D.tmp" "$D"; }
mkdir -p "$LP_OUT/logs" "$PACK"
setsid nohup flock -n -o "$ROOT/$R.lock" flock -o "$ROOT/run.lock" bash "$D/chain.sh" >> "$LP_OUT/logs/main.log" 2>&1 < /dev/null &
pgrep -f "^bash $D/share.sh" > /dev/null || setsid nohup bash "$D/share.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
sleep 15; pgrep -af "run.lock" | cut -c1-170; tail -n 4 "$ROOT/out/r17/logs/main.log"
ls -l "$ROOT/out/share" | tail -n 12
exit 0
