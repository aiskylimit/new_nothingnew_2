#!/usr/bin/env bash
# starts r30 beside our r23
set -uo pipefail
cd "$(dirname "$0")"
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn USE_HUB_KERNELS=NO FLASHINFER_NO_DOWNLOAD=1 DO_NOT_TRACK=1
date -u; ls -d /mnt/local/uvenvs/na27 "$ROOT"/models/{dense14,dense26}/config.json
S=$(cat ./*.py ./*.sh | sha256sum | cut -c1-12); R=r30
D=$ROOT/code/$R-$S; export LP_OUT=$ROOT/out/$R
[ -d "$D" ] || { mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp/" && mv "$D.tmp" "$D"; }
mkdir -p "$LP_OUT/logs"
setsid nohup flock -n -o "$ROOT/$R.lock" bash "$D/chain.sh" "$R" >> "$LP_OUT/logs/main.log" 2>&1 < /dev/null &
sleep 3
pgrep -f "^bash $D/share.sh" > /dev/null || setsid nohup bash "$D/share.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
sleep 35; pgrep -af "chain.sh|t23.py|n1.py|v1.py|v2.py" | cut -c1-170; tail -n 3 "$ROOT/out/r23/logs/main.log"; tail -n 5 "$LP_OUT/logs/main.log"; tail -qn 1 "$LP_OUT"/logs/*.log | cut -c1-200; nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv
exit 0
