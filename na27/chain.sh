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
A=mdev+dev; H=mdev+dev
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
need() { local i; for i in $(seq 900); do [ "$(free)" -gt "$1" ] && return; sleep 20; done; log "memory never free"; }
t() { local n=$1; shift; need 62000; trn s_$n --rows 25000 "$@"; }
p=plain-25000_101; d=drop-25000_101; export LP_RAW=${LP_SRC%/r32}/r36/raw
sw() { export LP_SWAP="$2"; need 22000; ( export LP_KV=12 LP_VMEM=0.08; flock 9; run "q_$1" $PY q.py ) 9> "$O/w.lock"; }
sw short "mdev|$p,$d,$p@0.25|base,$p,$d,$p@0.25"
for i in $(seq 1440); do flock -n "$LP_BASE/r38.lock" true && break; sleep 30; done
t m1 --arm plain --lr 2e-4 --mix 1; { need 60000; w m1 "plain-25000-m1_101:$H"; } &
t m2 --arm plain --lr 2e-4 --mix 2; need 60000; w m2 "plain-25000-m2_101:$H"
for i in $(seq 700); do [ -f "$LP_RAW/drop_101_m500_4.json" ] && [ -f "$LP_RAW/plain_101_m500_4.json" ] && break; sleep 30; done
sw full "mdev|plain_101,drop_101|base,plain_101,drop_101 m500|plain_101,drop_101|base,plain_101,drop_101"
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
