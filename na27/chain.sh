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
Z=m500+gsm+mdev+dev; G=$LP_SRC/big/ouro14
busy() { pgrep -f "na27/bin/python (h1.py|n1.py train) " | wc -l; }
slot() { while :; do exec 8> "$O/slot.lock"; flock 8; [ "$(busy)" -lt 3 ] && [ "$(free)" -gt 62000 ] && return; exec 8>&-; sleep 30; done; }
tr3() { local n=$1 f=$2; shift 2; [ -f "$G/$f.pt" ] && return; while pgrep -f "h1.py.* $M3\$" > /dev/null; do sleep 30; done; [ -f "$G/$f.pt" ] && return; slot; ( exec 8>&-; trn "$n" "$@" ) & local q=$!; sleep 150; exec 8>&-; wait $q; }
ww() { local k; for k in $(seq 60); do need 24000; ( export LP_KV=14 LP_VMEM=0.1; w "$1" "$2" ); [ -f "$O/k/ouro14/$3" ] && return; sleep 60; done; }
D1="--rows 25000 --arm drop --lr 5e-5 --seed 101"
P1="--arm plain --lr 2e-4 --seed 101"
ww c1 "plain-25000-c1_101:$H" plain-25000-c1_101_dev_4.jsonl
( M3="$D1 --cut 1"; tr3 s_d1 drop-25000-c1_101 $D1 --cut 1; ww d1 "drop-25000-c1_101:$H" drop-25000-c1_101_dev_4.jsonl ) &
sleep 5
( M3="$D1 --mix 1"; tr3 s_dm drop-25000-m1_101 $D1 --mix 1; ww dm "drop-25000-m1_101:$H" drop-25000-m1_101_dev_4.jsonl ) &
sleep 5
( M3="$P1 --cut 1"; tr3 f_c1 plain-c1_101 $P1 --cut 1; ww f_c1 "plain-c1_101:$Z" plain-c1_101_dev_4.jsonl ) &
sleep 200
( M3="$P1 --thin 1"; tr3 f_t1 plain-t1_101 $P1 --thin 1; ww f_t1 "plain-t1_101:$Z" plain-t1_101_dev_4.jsonl ) &
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
