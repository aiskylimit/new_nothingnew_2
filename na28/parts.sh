#!/usr/bin/env bash
# parts.sh <run id>: two archives below the pull limit from one finished run
set -uo pipefail
R=/mnt/local/aiskylimit_new_nothingnew_2/na27/out; T=$R/pack/t; I=${1:-r2}; mkdir -p "$T"; cd "$R/$I" || exit 0
mk() { local n=$1; shift; find "$@" -type f ! -name '*.tmp' | tar -czf "$T/$n.tmp" -T - && gzip -t "$T/$n.tmp" && mv "$T/$n.tmp" "$T/$n.tar.gz"; }
mk ${I}a h o logs & mk ${I}f f & mk ${I}p p & wait
du -sh f h o p; ls -l "$T"/$I*; sha256sum "$T"/$I*.tar.gz; tail -n 3 logs/main.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
exit 0
