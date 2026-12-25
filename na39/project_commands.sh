#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
source /mnt/local/uvenvs/na27/bin/activate || exit 0
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
RID=${1:-r13}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_NO_DOWNLOAD=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT LP_OUT=$ROOT/out/$RID PACK=$ROOT/out/pack/$RID
mkdir -p "$LP_OUT/logs" "$PACK"
D=$ROOT/code/$RID-$(cat *.py *.sh | sha256sum | cut -c1-12)
[ -d "$D" ] || { rm -rf "$D.tmp"; mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp"/ && mv "$D.tmp" "$D"; }
L=$LP_OUT/logs/main.log
ls "$ROOT"/x/h_*/*.parquet | wc -l; ls "$ROOT"/models/q14/*.safetensors | wc -l; ls -l "$ROOT"/out/r7/g/ouro26/own.jsonl "$ROOT"/out/r7/g/ouro14/own.jsonl || { echo "source files missing: not queued"; exit 0; }
# replace an earlier copy of this run only while it is still waiting
if pgrep -f "^bash $ROOT/code/$RID-" > /dev/null; then echo "$RID already running: not replaced"; exit 0; fi
for p in $(pgrep -f "^flock -o $ROOT/run.lock bash $ROOT/code/$RID-"); do echo "cancel waiting $p"; kill "$p"; done; sleep 2
setsid nohup flock -n -o "$ROOT/$RID.lock" flock -o "$ROOT/run.lock" bash "$D/chain.sh" >> "$L" 2>&1 < /dev/null &
echo "queued $RID, waits for run.lock"; sleep "${WATCH_S:-45}"; tail -n 20 "$L"; ls -l "$ROOT"/x/s_gsm 2>&1; pgrep -af "$RID.lock|run.lock" | cut -c1-150
exit 0
