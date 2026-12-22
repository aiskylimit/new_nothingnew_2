#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
source /mnt/local/uvenvs/na27/bin/activate || exit 0
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
RID=${1:-r2}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT LP_OUT=$ROOT/out/$RID PACK=$ROOT/out/pack/$RID
mkdir -p "$LP_OUT/logs" "$PACK"
D=$ROOT/code/$RID-$(cat *.py *.sh | sha256sum | cut -c1-12)
[ -d "$D" ] || { rm -rf "$D.tmp"; mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp"/ && mv "$D.tmp" "$D"; }
L=$LP_OUT/logs/main.log
setsid nohup flock -n -o "$ROOT/$RID.lock" flock -o "$ROOT/run.lock" bash "$D/chain.sh" >> "$L" 2>&1 < /dev/null &
echo "queued $RID, waits for run.lock"; sleep "${WATCH_S:-10}"; tail -n 20 "$L"; tail -n 3 "$ROOT/out/r1/logs/main.log"
exit 0
