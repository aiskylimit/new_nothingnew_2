#!/usr/bin/env bash
# read-only state check: starts nothing, stops nothing, writes nothing
R=/mnt/local/aiskylimit_new_nothingnew_2/na27
date -u; hostname; uptime -s; uptime
df -h / /mnt/local 2>&1; ls -ld --time-style=+%FT%T /mnt/local /mnt/local/* 2>&1 | head -20
echo "== project"; ls -l --time-style=+%FT%T "$R" "$R/models" "$R/code" 2>&1 | tail -40
echo "== out"; ls -l --time-style=+%FT%T "$R/out" "$R/out/r45" "$R/out/share" 2>&1 | tail -60
echo "== env"; ls -d /mnt/local/uvenvs/* 2>&1 | head
echo "== log"; tail -n 8 "$R/out/r45/logs/main.log" 2>&1 | cut -c1-200
echo "== ours"; pgrep -af "na27" | cut -c1-160 | head -20
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
