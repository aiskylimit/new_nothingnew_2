#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rm -f "$LP_OUT/logs/failed.txt"
PY=/mnt/local/uvenvs/na27/bin/python; O=$LP_OUT
$PY -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$O/logs/versions.txt" 2>&1
run() { local n=$1 t; shift; for t in 1 2; do log "$n try=$t"; "$@" >> "$O/logs/$n.log" 2>&1 && { log "$n rc=0"; return 0; }; tail -n 2 "$O/logs/$n.log" | cut -c1-300; sleep 30; done; log "$n FAILED"; echo "$n" >> "$O/logs/failed.txt"; return 1; }
w() { export LP_JOBS="$2"; ( flock 9; run "w_$1" $PY v.py write; run "c_$1" $PY v.py check ) 9> "$O/w.lock"; }
trn() { local n=$1; shift; LP_OUT=$LP_SRC run "$n" $PY h1.py --model ouro14 --sets "" "$@"; }
A=mdev+dev; H=mdev+dev
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
need() { local i; for i in $(seq 900); do [ "$(free)" -gt "$1" ] && return; sleep 20; done; log "memory never free"; }
t() { local n=$1; shift; need 62000; trn s_$n --rows 25000 "$@"; }
export LP_RAW=$LP_BASE/out/r36/raw:$O/raw
sw() { export LP_SWAP="$2"; need 22000; ( export LP_KV=12 LP_VMEM=0.08 LP_OUT=$3; flock 9; run "q_$1" $PY q.py ) 9> "$O/q.lock"; }
P2=plain_101,drop_101
( sw full "m500|$P2|base,$P2 mdev|$P2|base,$P2" "$LP_BASE/out/r39" ) &
sleep 60
( export LP_KV=20 LP_VMEM=0.14; need 34000; w m1 "plain-25000-t1_101:$H plain-25000-t1_101@0.25:$H plain-25000-t1_101@0.5:$H" ) &
wait
for i in $(seq 1440); do flock -n "$LP_BASE/r39.lock" true && break; sleep 30; done
Z=m500+gsm+mdev+dev
seed() { local s=$1 a=$2; shift 2; need 62000; trn "f_${a}_$s" --arm $a --seed $s "$@"; ( export LP_KV=30 LP_VMEM=0.2; need 45000; w "${a}_$s" "${a}_$s:$Z" ); }
for s in 102 103; do
  seed $s drop --lr 5e-5 & sleep 180
  seed $s plain --lr 2e-4 & wait
  sw s$s "m500|plain_$s,drop_$s|base,plain_$s,drop_$s mdev|plain_$s,drop_$s|base,plain_$s,drop_$s" "$O"
done
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
