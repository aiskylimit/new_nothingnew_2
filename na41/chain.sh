#!/usr/bin/env bash
# text job only: shares the card with the run that holds run.lock, starts when that run is up and enough memory is free
set -uo pipefail
cd "$(dirname "$0")"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD"
q() { nvidia-smi --query-gpu=$1 --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
if [ "${SOLO:-0}" != 1 ]; then
for i in $(seq 60); do U=$(q memory.used); [ "${U:-0}" -gt 20000 ] && break; sleep 10; done
log "other run holds ${U} MiB"; sleep 240
for i in $(seq 240); do F=$(q memory.free); [ "${F:-0}" -gt 75000 ] && break; sleep 30; done
[ "${F:-0}" -gt 75000 ] || { log "only ${F} MiB free: stop"; log "end rc=1"; exit 1; }
log "free ${F} MiB"
fi
rm -f "$LP_OUT/logs/failed.txt"; mkdir -p "$LP_OUT/own" "$LP_OUT/k"
for m in ouro26 ouro14; do cp -n "$LP_BASE/out/r7/g/$m/own.jsonl" "$LP_OUT/own/$m.jsonl" 2>/dev/null; done
(cd "$LP_OUT/own" && printf "%s\n" "22e6cb729f386e99e90f9ee9fc9115ac8614e837a6a45e1545ea99fcb26aff1a  ouro26.jsonl" "52e1463ee18edad0e25edd23dd040a5a66d1fe94f89e6641ae59f4c56b9f0fd5  ouro14.jsonl" | sha256sum -c) || { log "source files wrong: stop"; log "end rc=1"; exit 1; }
for m in ouro26 ouro14; do
  for t in 1 2; do
    log "$m/text: start try=$t"; python q17.py --model "$m" >> "$LP_OUT/logs/${m}_s.log" 2>&1; r=$?; log "$m/text: rc=$r"
    [ $r = 0 ] && break; tail -n 5 "$LP_OUT/logs/${m}_s.log"; sleep 60
  done
  grep -h ': asked\|sources (kept' "$LP_OUT/logs/${m}_s.log"
  [ $r = 0 ] || echo "$m/text" >> "$LP_OUT/logs/failed.txt"
done
(cd "$LP_OUT" && tar -czf "$PACK/all.tar.gz.tmp" k logs && mv "$PACK/all.tar.gz.tmp" "$PACK/all.tar.gz"; cd "$PACK" && sha256sum all.tar.gz > part.sums; ls -l)
rc=0; [ -f "$LP_OUT/logs/failed.txt" ] && rc=1
log "end rc=$rc"; exit $rc
