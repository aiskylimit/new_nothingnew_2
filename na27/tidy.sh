#!/usr/bin/env bash
# our own r22 dense26 step only: shows its state and, if its log has been silent for over an hour, ends it so that the chain starts it again
R=/mnt/local/aiskylimit_new_nothingnew_2/na27; L=$R/out/r22/logs/dense26_k.log
date -u; ls -l --time-style=full-iso "$L"; tail -n 3 "$L" | cut -c1-200; cat "$R"/out/r22/logs/main.log; ls -l "$R"/out/r22/k/dense26
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; nvidia-smi -i 7 --query-gpu=uuid,memory.used,utilization.gpu,power.draw --format=csv
P=""
for p in $(pgrep -f "^python f1.py --model dense26$"); do
  case "$(readlink /proc/"$p"/cwd)" in "$R"/code/r22-*) P="$P $p" ;; esac
done
echo "ours:$P"
for p in $P; do
  ps -o pid,ppid,user,stat,etime,time,pcpu,rss,wchan:30,cmd -p "$p"; ps -L -o stat,pcpu,wchan:30,comm -p "$p" | sort | uniq -c | sort -rn | head -8
  for x in /mnt/local/uvenvs/*/bin/py-spy; do [ -x "$x" ] && { timeout 30 "$x" dump --pid "$p" | head -40; break; }; done
done
age=$(( $(date +%s) - $(stat -c %Y "$L") )); echo "silent for $age s"
if [ -n "$P" ] && [ "$age" -gt 3600 ]; then
  for p in $P; do kill -TERM "$p"; done; sleep 20
  for p in $P; do [ -d /proc/"$p" ] && [ "$(readlink /proc/"$p"/cwd)" != "${PWD}" ] && grep -qz "dense26" /proc/"$p"/cmdline && kill -KILL "$p"; done
  sleep 40; pgrep -af "f1.py --model dense26"; tail -n 4 "$R"/out/r22/logs/main.log
  nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv
fi
exit 0
