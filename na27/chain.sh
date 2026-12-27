#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rc=0
for n in drop pair view agree plain pair10 pair100; do for s in mdev dev; do
  for t in 1 2 3; do
    /mnt/local/uvenvs/na27/bin/python q1.py ${n}-25000_101 $s >> "$LP_OUT/logs/q.log" 2>&1 && break
    log "$n $s try $t failed"; tail -n 2 "$LP_OUT/logs/q.log" | cut -c1-300; [ $t = 3 ] && rc=1; sleep 300
  done; log "$n $s passed"
done; done
log "end rc=$rc"; exit $rc
