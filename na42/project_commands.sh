#!/usr/bin/env bash
# two jobs behind the lock: the text job r15 (../na41) and the tuning job r16; they share the card
set -uo pipefail
cd "$(dirname "$0")"
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_NO_DOWNLOAD=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT SOLO=1
ls -l "$ROOT"/models/d4/*.safetensors "$ROOT"/x/s_gsm; ls -d /mnt/local/uvenvs/na42 /mnt/local/uvenvs/na27
if pgrep -f "^bash $ROOT/code/(q15|r16)" > /dev/null; then echo "already running"; exit 0; fi
# our own r15 copy that still waits for memory: end its session, the copy below replaces it
for p in $(pgrep -f "^bash $ROOT/code/r15-"); do
  grep -q 'text: start' "$ROOT/out/r15/logs/main.log" && { echo "r15 already works"; continue; }
  s=$(ps -o sid= -p "$p" | tr -d ' '); [ -n "$s" ] && [ "$s" != "$(ps -o sid= -p $$ | tr -d ' ')" ] && pkill -TERM -s "$s"
done
D=$ROOT/code/r16-$(cat ./*.py ./*.sh ../na41/*.py ../na41/*.sh | sha256sum | cut -c1-12)
[ -d "$D" ] || { mkdir -p "$D.tmp/a" "$D.tmp/b" && cp ../na41/*.py ../na41/*.sh "$D.tmp/a/" && cp ./*.py ./*.sh "$D.tmp/b/" && mv "$D.tmp" "$D"; }
for r in r15 r16; do mkdir -p "$ROOT/out/$r/logs" "$ROOT/out/pack/$r"; done
cat > "$D/both.sh" <<X
(source /mnt/local/uvenvs/na27/bin/activate; LP_OUT=$ROOT/out/r15 PACK=$ROOT/out/pack/r15 bash $D/a/chain.sh >> $ROOT/out/r15/logs/main.log 2>&1) &
LP_OUT=$ROOT/out/r16 PACK=$ROOT/out/pack/r16 bash $D/b/chain.sh >> $ROOT/out/r16/logs/main.log 2>&1
wait
X
setsid nohup flock -n -o "$ROOT/r16.lock" flock -o "$ROOT/run.lock" bash "$D/both.sh" >> "$ROOT/out/r16/logs/queue.log" 2>&1 < /dev/null &
sleep 40; pgrep -af "run.lock" | cut -c1-150; tail -n 5 "$ROOT/out/r15/logs/main.log"; tail -n 3 "$ROOT/out/r14/logs/main.log"
exit 0
