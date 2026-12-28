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
A=mdev+dev; Z=mdev+dev+gsm+m500
{ w short "drop-25000_101:$A plain-25000_101:$A plain-25000_101@0.5:$A plain-25000_101@0.25:$A plain-25000_101@0.75:$A base:$Z pair-25000_101:$A"; } &
{ trn s_plain5 --arm plain --lr 5e-5 --rows 25000 && w plain5 "plainlr5e-05-25000_101:$A"
  trn f_drop --arm drop --lr 5e-5 && w fdrop "drop_101:$Z drop_101@0.75:$A drop_101@0.5:$A"; } &
sleep 90
{ trn f_plain --arm plain --lr 2e-4 && w fplain "plain_101:$Z plain_101@0.75:$A plain_101@0.5:$A plain_101@0.25:$A"; } &
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
