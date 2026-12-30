#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LP_SRC=$ROOT/out/r32 LP_KV=40 LP_VMEM=0.27 LP_FUSE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn USE_HUB_KERNELS=NO FLASHINFER_NO_DOWNLOAD=1 DO_NOT_TRACK=1
date -u; ls -d /mnt/local/uvenvs/na27/bin/python || exit 0
[ "$(find "$ROOT"/x/ -type f -size +0 | wc -l)" -ge 40 ] || { echo "data not complete"; find "$ROOT"/x/ -type f; exit 0; }
(cd "$ROOT/models" && printf '%s  %s\n' 58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af ouro14/model.safetensors 2fdf9805a3510b7dc82959a2db4872ef767a5bdc55520c6a1b54fc3e463c1bba ouro26/model.safetensors | sha256sum -c -) || exit 0
S=$(cat ./*.py ./*.sh | sha256sum | cut -c1-12); R=r45
D=$ROOT/code/$R-$S; export LP_OUT=$ROOT/out/$R
[ -d "$D" ] || { mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp/" && mv "$D.tmp" "$D"; }
mkdir -p "$LP_OUT/logs"
pkill -f "^bash $ROOT/code/r45-[0-9a-f]*/chain.sh"; pkill -f "^/mnt/local/uvenvs/na27/bin/python r.py$"; sleep 3
pkill -f "na27/code/r[34][0-9]-[0-9a-f]*/share.sh"; sleep 3
for p in $(pgrep -f "^/mnt/local/uvenvs/na27/bin/python tu.py (train --arm plain --seed 102|write)$"); do c=$(pgrep -P "$p"); echo "own $p $c"; kill $p $c; done; sleep 15
setsid nohup flock -n -o "$ROOT/$R.lock" bash "$D/chain.sh" "$R" >> "$LP_OUT/logs/main.log" 2>&1 < /dev/null &
sleep 3
pgrep -f "^bash $D/share.sh" > /dev/null || setsid nohup bash "$D/share.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
sleep 35; pgrep -af "chain.sh|h1.py|v.py|n1.py|r.py|q.py|s1.py" | cut -c1-170; tail -n 5 "$LP_OUT/logs/main.log"; tail -qn 1 "$LP_OUT"/logs/*.log | cut -c1-200; nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv
exit 0
