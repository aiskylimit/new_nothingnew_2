#!/usr/bin/env bash
# project_commands.sh <run id> ...: each run waits behind the shared lock, in the given order
set -uo pipefail
cd "$(dirname "$0")"
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT
ls -d /mnt/local/uvenvs/na27 "$ROOT"/models/{ouro14,ouro26,dense14,dense26}/config.json; sha256sum "$ROOT"/out/r17/k/*/pairs.jsonl
S=$(cat ./*.py ./*.sh | sha256sum | cut -c1-12)
for R in "$@"; do
  D=$ROOT/code/$R-$S; export LP_OUT=$ROOT/out/$R PACK=$ROOT/out/pack/$R
  [ -d "$D" ] || { mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp/" && mv "$D.tmp" "$D"; }
  mkdir -p "$LP_OUT/logs" "$PACK"
  setsid nohup flock -n -o "$ROOT/$R.lock" flock -o "$ROOT/run.lock" bash "$D/chain.sh" "$R" >> "$LP_OUT/logs/main.log" 2>&1 < /dev/null &
  sleep 3
done
pgrep -f "^bash $D/share.sh" > /dev/null || setsid nohup bash "$D/share.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
sleep 10; pgrep -af "run.lock" | cut -c1-170; ls -l "$ROOT/out/share" | tail -n 25
exit 0
