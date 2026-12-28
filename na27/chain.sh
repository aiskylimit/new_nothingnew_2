#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rm -f "$LP_OUT/logs/failed.txt"
PY=/mnt/local/uvenvs/na27/bin/python; O=$LP_OUT
$PY -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$O/logs/versions.txt" 2>&1
$PY r.py
log end
