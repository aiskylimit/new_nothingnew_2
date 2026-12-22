#!/usr/bin/env bash
echo "host $(hostname) user $(whoami) up since $(uptime -s 2>/dev/null)"
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory,name --format=csv
F=user:16,pid,ppid,lstart,etime,pcpu,args
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -un); do
  if [ -d "/proc/$p" ]; then
    ps -ww -o $F -p "$p" --no-headers | cut -c1-260
    q=$p
    for _ in 1 2 3; do q=$(ps -o ppid= -p "$q" | tr -d ' '); [ "${q:-0}" -gt 0 ] || break; echo "   parent: $(ps -ww -o $F -p "$q" --no-headers | cut -c1-260)"; done
    echo "   cwd: $(readlink /proc/$p/cwd 2>/dev/null || echo '?')  cgroup: $(tail -n 1 /proc/$p/cgroup 2>/dev/null | cut -c1-160)"
  else echo "pid $p not visible from here (other container or host)"; fi
done
echo "python processes:"; ps -ww -eo $F --sort=start_time | grep -i "[p]ython" | cut -c1-220 | head -30
