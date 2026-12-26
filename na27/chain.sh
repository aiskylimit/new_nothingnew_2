#!/usr/bin/env bash
# chain.sh <run id>: one arm again and gradient checks, side by side with our other run on the same card
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"; rm -f "$LP_OUT/logs/failed.txt"
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
for i in $(seq 40); do F=$(free); [ "${F:-0}" -gt 80000 ] && break; sleep 15; done
[ "${F:-0}" -gt 80000 ] || { log "only ${F} MiB free: not starting"; log "end rc=1"; exit 1; }
E=/mnt/local/uvenvs
$E/na27/bin/python -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$LP_OUT/logs/versions.txt" 2>&1
lane() { # name env silent-limit-seconds command...: two tries; a log that is silent too long ends that try
  local n=$1 e=$2 q=$3 t r=0 p f; shift 3; f=$LP_OUT/logs/$n.log
  for t in 1 2; do
    log "$n: start try=$t"; "$E/$e/bin/python" "$@" >> "$f" 2>&1 & p=$!
    while kill -0 $p 2>/dev/null; do sleep 20; [ $(($(date +%s) - $(stat -c %Y "$f"))) -gt "$q" ] && { log "$n: silent, ending pid $p"; kill -TERM $p; sleep 20; kill -KILL $p 2>/dev/null; }; done
    wait $p; r=$?; log "$n: rc=$r"; [ $r = 0 ] && break; tail -n 4 "$f" | cut -c1-300; sleep 20
  done
  [ $r = 0 ] || echo "$n" >> "$LP_OUT/logs/failed.txt"
}
case $RID in
  r26)
    (lane w_ouro26 na27 2400 w1.py --model ouro26) & (lane g_ouro14 na27 1200 g1.py ouro14; lane g_ouro26 na27 1800 g1.py ouro26; lane w_ouro14 na27 2400 w1.py --model ouro14) & ;;
  *) log "unknown run"; log "end rc=1"; exit 1 ;;
esac
wait
rc=0; [ -f "$LP_OUT/logs/failed.txt" ] && { rc=1; log "FAILED: $(tr '\n' ' ' < "$LP_OUT/logs/failed.txt")"; }
log "end rc=$rc"; exit $rc
