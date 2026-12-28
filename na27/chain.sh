#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rm -f "$LP_OUT/logs/failed.txt"
PY=/mnt/local/uvenvs/na27/bin/python; O=$LP_OUT
$PY -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$O/logs/versions.txt" 2>&1
run() { local n=$1 t; shift; for t in 1 2 3 4; do log "$n try=$t"; "$@" >> "$O/logs/$n.log" 2>&1 && { log "$n rc=0"; return 0; }; tail -n 2 "$O/logs/$n.log" | cut -c1-300; sleep 90; done; log "$n FAILED"; echo "$n" >> "$O/logs/failed.txt"; return 1; }
w() { export LP_JOBS="$2"; ( flock 9; run "w_$1" $PY v.py write; run "c_$1" $PY v.py check ) 9> "$O/w.lock"; }
trn() { local n=$1; shift; LP_OUT=$LP_SRC run "$n" $PY h1.py --model ouro14 --sets "" "$@"; }
A=mdev+dev; H=mdev+dev
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
need() { local i; for i in $(seq 900); do [ "$(free)" -gt "$1" ] && return; sleep 20; done; log "memory never free"; }
t() { local n=$1; shift; need 62000; trn s_$n --rows 25000 "$@"; }
Z=m500+gsm+mdev+dev
ww() { need 34000; ( export LP_KV=24 LP_VMEM=0.16; w "$1" "$2" ); }
t c1 --arm plain --lr 2e-4 --seed 101 --cut 1; ww c1 "plain-25000-c1_101:$H" &
t d1 --arm drop --lr 5e-5 --seed 101 --cut 1; ww d1 "drop-25000-c1_101:$H" &
need 62000; trn f_c1 --arm plain --lr 2e-4 --seed 101 --cut 1; ww f_c1 "plain-c1_101:$Z" &
need 62000; trn f_t1 --arm plain --lr 2e-4 --seed 101 --thin 1; ww f_t1 "plain-t1_101:$Z"
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
