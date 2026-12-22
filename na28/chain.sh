#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
for i in $(seq 40); do U=$(used); [ "${U:-0}" -lt 10000 ] && break; sleep 15; done
[ "${U:-0}" -lt 10000 ] || { log "gpu holds ${U} MiB: not starting"; log "end rc=1"; exit 1; }
[ -f "$LP_OUT/prompts/protoqa_scraped.jsonl" ] || python make_prompts.py "$LP_BASE/out/r1/prompts" "$LP_OUT/prompts" || { log "end rc=1"; exit 1; }
pack() { local t=$PACK/all.tar.gz.$BASHPID; (cd "$LP_OUT" && { find f h o p logs -type f ! -name '*.tmp' 2>/dev/null || true; } | tar --warning=no-file-changed -czf "$t" -T -); gzip -t "$t" && mv "$t" "$PACK/all.tar.gz"; }
lane() {
  local m=$1 j t q r=0
  for j in f h o p; do
    q=q2.py; case $j in h|o) q=q3.py;; esac
    for t in 1 2; do
      log "$m/$j: start try=$t"; python $q --model "$m" --job "$j" >> "$LP_OUT/logs/${m}_$j.log" 2>&1; r=$?
      log "$m/$j: rc=$r"; [ $r = 0 ] && break; tail -n 4 "$LP_OUT/logs/${m}_$j.log"
    done
    [ $r = 0 ] || echo "$m/$j" >> "$LP_OUT/logs/failed.txt"
    pack
  done
}
rm -f "$LP_OUT/logs/failed.txt"
lane ouro26 & A=$!; sleep 60; lane ouro14 & B=$!
wait $A $B; pack
rc=0; [ -f "$LP_OUT/logs/failed.txt" ] && { rc=1; log "FAILED: $(tr '\n' ' ' < "$LP_OUT/logs/failed.txt")"; }
ls -l "$PACK"; log "end rc=$rc"; exit $rc
