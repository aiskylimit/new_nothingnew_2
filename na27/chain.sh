#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rm -f "$LP_OUT/logs/failed.txt"
PY=/mnt/local/uvenvs/na27/bin/python; O=$LP_OUT
$PY -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$O/logs/versions.txt" 2>&1
run() { local n=$1 t; shift; for t in 1 2; do log "$n try=$t"; "$@" >> "$O/logs/$n.log" 2>&1 && { log "$n rc=0"; return 0; }; tail -n 2 "$O/logs/$n.log" | cut -c1-300; sleep 30; done; log "$n FAILED"; echo "$n" >> "$O/logs/failed.txt"; return 1; }
w() { export LP_JOBS="$2"; ( flock 9; run "w_$1" $PY v.py write; run "c_$1" $PY v.py check ) 9> "$O/w.lock"; }
trn() { local n=$1; shift; LP_OUT=$LP_SRC run "$n" $PY h1.py --model ouro14 --seed 101 --sets "" "$@"; }
A=mdev+dev
{ w grid4 "drop-25000_101@0.25:$A drop-25000_101@0.5:$A plain-25000_101@0.125:$A drop-25000_101@0.125:$A plain-25000_101@0.375:$A plainlr5e-05-25000_101@0.25:$A plainlr5e-05-25000_101@0.5:$A"; } &
{ for l in 2 1; do export LP_LOOPS=$l; n=plain-25000-L${l}_101
    trn s_L$l --arm plain --lr 2e-4 --rows 25000 --tl $l && w L$l "$n:$A $n@0.25:$A $n@0.5:$A $n@0.125:$A base:$A"; done; } &
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
