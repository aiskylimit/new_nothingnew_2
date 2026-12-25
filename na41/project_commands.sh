#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
source /mnt/local/uvenvs/na27/bin/activate || exit 0
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
RID=${1:-r15}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_NO_DOWNLOAD=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT LP_OUT=$ROOT/out/$RID PACK=$ROOT/out/pack/$RID
mkdir -p "$LP_OUT/logs" "$PACK"
D=$ROOT/code/$RID-$(cat *.py *.sh | sha256sum | cut -c1-12)
[ -d "$D" ] || { rm -rf "$D.tmp"; mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp"/ && mv "$D.tmp" "$D"; }
L=$LP_OUT/logs/main.log
ls "$ROOT"/x/h_*/*.parquet | wc -l; ls "$ROOT"/models/q14/*.safetensors | wc -l; ls -l "$ROOT"/out/r7/g/ouro26/own.jsonl "$ROOT"/out/r7/g/ouro14/own.jsonl || { echo "source files missing: not queued"; exit 0; }
# end our own run r13 (its texts did not pass the check); only processes of its own session
for p in $(pgrep -f "^bash $ROOT/code/r13-"); do
  s=$(ps -o sid= -p "$p" | tr -d ' ')
  [ -n "$s" ] && [ "$s" != "$(ps -o sid= -p $$ | tr -d ' ')" ] || continue
  echo "stop r13 session $s"; ps -o pid,sid,args -s "$s" | cut -c1-150; pkill -TERM -s "$s"; sleep 8; pkill -KILL -s "$s"
  echo "[$(date -u +%FT%TZ)] stopped on purpose; end rc=143" >> "$ROOT/out/r13/logs/main.log"
done
if pgrep -f "^bash $ROOT/code/$RID-" > /dev/null; then echo "$RID already running"; exit 0; fi
setsid nohup flock -n -o "$ROOT/$RID.lock" bash "$D/chain.sh" >> "$L" 2>&1 < /dev/null &
sleep "${WATCH_S:-45}"; tail -n 20 "$L"; tail -n 4 "$ROOT/out/r14/logs/main.log"; pgrep -af "run.lock|$RID.lock" | cut -c1-150; nvidia-smi -i "$CUDA_VISIBLE_DEVICES" | tail -n 12
exit 0
