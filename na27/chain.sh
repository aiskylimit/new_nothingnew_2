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
export LP_RAW=$LP_BASE/out/r36/raw
B=$LP_SRC/big/ouro14; mkdir -p "$O/big" "$O/k"; [ -e "$O/big/train_0.pt" ] || ln -s "$LP_SRC/big/train_0.pt" "$O/big/train_0.pt"
( need 26000; export LP_LOOK="plain_101 drop_101"; run look $PY n1.py look ) &
sleep 90
need 62000; run f_ref $PY n1.py train --model ouro14 --sets "" --arm drop --lr 5e-5 --seed 101 && cp "$O/big/ouro14/drop_101.pt" "$B/dropref_101.pt"
( export LP_KV=30 LP_VMEM=0.2; need 45000; w ref "dropref_101:m500+gsm+mdev+dev" )
wait
[ -f "$O/logs/failed.txt" ] && log "FAILED: $(cat "$O/logs/failed.txt" | xargs)"
log end
