#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"
lane() { local n=$1 t; shift; for t in 1 2; do log "$n try=$t"; /mnt/local/uvenvs/na27/bin/python s1.py "$@" >> "$LP_OUT/logs/$n.log" 2>&1 && { log "$n rc=0"; return; }; tail -n 2 "$LP_OUT/logs/$n.log" | cut -c1-300; sleep 60; done; log "$n FAILED"; }
lane r rep same,skip,block
lane g gate read,last,first,prompt
log "end"
