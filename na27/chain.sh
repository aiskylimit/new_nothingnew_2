#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rm -f "$LP_OUT/logs/failed.txt"
for i in $(seq 1440); do flock -n "$LP_BASE/r31.lock" true && break; sleep 30; done
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
for i in $(seq 40); do F=$(free); [ "${F:-0}" -gt 120000 ] && break; sleep 15; done
[ "${F:-0}" -gt 120000 ] || { log "only ${F} MiB free: not starting"; log "end rc=1"; exit 1; }
E=/mnt/local/uvenvs
$E/na27/bin/python -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$LP_OUT/logs/versions.txt" 2>&1
lane() { # name env silent-limit-seconds command...: two tries; a log that is silent too long ends that try
  local n=$1 e=$2 q=$3 t r=0 p f; shift 3; f=$LP_OUT/logs/$n.log
  for t in 1 2; do
    log "$n: start try=$t"; "$E/$e/bin/python" "$@" >> "$f" 2>&1 & p=$!
    while kill -0 $p 2>/dev/null; do sleep 20; [ $(($(date +%s) - $(stat -c %Y "$f"))) -gt "$q" ] && { log "$n: silent, ending pid $p"; kill -TERM $p; sleep 20; kill -KILL $p 2>/dev/null; }; done
    wait $p; r=$?; log "$n: rc=$r"; [ $r = 0 ] && break; tail -n 4 "$f" | cut -c1-300; sleep 20
  done
  r_last=$r; [ $r = 0 ] || echo "$n" >> "$LP_OUT/logs/failed.txt"
}
case $RID in
  r32)
    H="h1.py --model ouro14 --seed 101"
    S="--rows 25000 --sets mdev,dev"
    { lane s_plain na27 3600 $H --arm plain --lr 2e-4 $S --scales 1,0.5,0.25,0.75
      lane s_plain5 na27 3600 $H --arm plain --lr 5e-5 $S
      lane f_plain na27 3600 $H --arm plain --lr 2e-4 --sets mdev,dev,gsm,m500
      lane x_plain na27 3600 $H --arm plain --lr 2e-4 --scales 0.5,0.25,0.75 --sets mdev,dev; } &
    sleep 60
    { lane base na27 3600 $H --arm base --sets mdev,dev
      lane f_drop na27 3600 $H --arm drop --lr 5e-5 --sets mdev,dev,gsm,m500
      lane base2 na27 3600 $H --arm base
      lane x_drop na27 3600 $H --arm drop --lr 5e-5 --scales 0.5,0.75 --sets mdev,dev; } &
    wait ;;
  *) log "unknown run"; log "end rc=1"; exit 1 ;;
esac
wait
rc=0; [ -f "$LP_OUT/logs/failed.txt" ] && { rc=1; log "FAILED: $(tr '\n' ' ' < "$LP_OUT/logs/failed.txt")"; }
log "end rc=$rc"; exit $rc
