#!/usr/bin/env bash
R=${1:-/mnt/local/aiskylimit_new_nothingnew_2/na27}
N=${2:-48022792280}
F=consolidated.safetensors
T=$R/models/judge/$F
date -u; df -h "$R" | tail -n 1
echo "before:"; ls -la "$R/models/judge" "$R"/x/* 2>&1
find "$R/models" "$R/x" -name "*$F*" -printf '%y %s %TT %p -> %l\n' 2>&1
good=""
if [ -f "$T" ] && [ "$(stat -Lc %s "$T")" = "$N" ]; then echo "target already full size"
else
  while IFS= read -r p; do [ "$(stat -c %s "$p")" = "$N" ] && good=$p && break; done < <(find "$R/x" "$R/models" -type f -name "*$F*")
  if [ -z "$good" ]; then echo "no full-size copy found"
  else
    if [ -e "$T" ] || [ -L "$T" ]; then A=$R/aside/$F.$(date +%s); mkdir -p "$R/aside" && mv -n "$T" "$A"; case $good in "$T"/*) good=$A/${good#"$T"/};; esac; fi
    if [ -e "$T" ] || [ -L "$T" ]; then echo "target still there: not linking"; else ln -s "$good" "$T" && echo "linked $T -> $good"; fi
  fi
fi
echo "after:"; ls -laL "$R/models/judge" 2>&1
ps -ww -eo pid,ppid,etime,pcpu,args | grep -E "[q]ueue_run|[p]ipeline.sh|[j]udge_b|[v]erify.py" | cut -c1-200
tail -n 3 "$R/out/r1/logs/main.log" "$R/out/r1/logs/judge_files.log" 2>&1
exit 0
