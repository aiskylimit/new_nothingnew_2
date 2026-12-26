#!/usr/bin/env bash
# starts r25 beside our r23; first ends the part of r23 that is no longer needed (its larger model), our own processes only
set -uo pipefail
cd "$(dirname "$0")"
ROOT=/mnt/local/aiskylimit_new_nothingnew_2/na27
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 LP_BASE=$ROOT
date -u; ls -d /mnt/local/uvenvs/na27 /mnt/local/uvenvs/na42 "$ROOT"/models/{dense14,dense26,ouro14,ouro26,d4}/config.json; ls "$ROOT"/out/r21/logs/*.pt
for p in $(pgrep -f "^python t23.py --model ouro26$"); do
  case "$(readlink /proc/"$p"/cwd)" in "$ROOT"/code/r23-*) ;; *) continue ;; esac
  q=$(ps -o ppid= -p "$p" | tr -d ' ')
  case "$(tr '\0' ' ' < /proc/"$q"/cmdline)" in "bash $ROOT/code/r23-"*"/chain.sh r23 "*)
    g=$(ps -o ppid= -p "$q" | tr -d ' ')
    case "$(tr '\0' ' ' < /proc/"$g"/cmdline)" in "bash $ROOT/code/r23-"*"/chain.sh r23 "*) echo "ending lane $q and step $p"; kill -TERM "$q"; sleep 1; kill -TERM "$p" ;; *) echo "parent of $q is not our chain, left alone" ;; esac ;;
  esac
done
S=$(cat ./*.py ./*.sh | sha256sum | cut -c1-12); R=r25
D=$ROOT/code/$R-$S; export LP_OUT=$ROOT/out/$R
[ -d "$D" ] || { mkdir -p "$D.tmp" && cp ./*.py ./*.sh "$D.tmp/" && mv "$D.tmp" "$D"; }
mkdir -p "$LP_OUT/logs"
setsid nohup flock -n -o "$ROOT/$R.lock" bash "$D/chain.sh" "$R" >> "$LP_OUT/logs/main.log" 2>&1 < /dev/null &
sleep 3
pgrep -f "^bash $D/share.sh" > /dev/null || setsid nohup bash "$D/share.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
sleep 35; pgrep -af "chain.sh|t23.py|f1.py|c2.py" | cut -c1-170; tail -n 3 "$ROOT/out/r23/logs/main.log"; tail -n 5 "$LP_OUT/logs/main.log"; tail -qn 1 "$LP_OUT"/logs/*.log | cut -c1-200; nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv
exit 0
