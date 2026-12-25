#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
for i in $(seq 40); do U=$(used); [ "${U:-0}" -lt 10000 ] && break; sleep 15; done
[ "${U:-0}" -lt 10000 ] || { log "gpu holds ${U} MiB: not starting"; log "end rc=1"; exit 1; }
pack() { local t=$PACK/all.tar.gz.$BASHPID; (cd "$LP_OUT" && { find k logs -type f ! -name '*.tmp' 2>/dev/null || true; } | tar --warning=no-file-changed -czf "$t" -T -); gzip -t "$t" && mv "$t" "$PACK/all.tar.gz"; }
lane() {
  local m=$1 j t r=0; local J=k
  for j in $J; do
    for t in 1 2; do
      log "$m/$j: start try=$t"; python q16.py --model "$m" >> "$LP_OUT/logs/${m}_$j.log" 2>&1; r=$?
      log "$m/$j: rc=$r"; [ $r = 0 ] && break; tail -n 4 "$LP_OUT/logs/${m}_$j.log"
    done
    [ $r = 0 ] || echo "$m/$j" >> "$LP_OUT/logs/failed.txt"
    pack
  done
}
rm -f "$LP_OUT/logs/failed.txt"
python -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$LP_OUT/logs/versions.txt" 2>&1
lane ouro26 & A=$!; sleep 60; lane ouro14 & B=$!
wait $A $B; pack
(cd "$PACK" && rm -f part.* && split -b 17500000 -d all.tar.gz part. && sha256sum all.tar.gz part.* > part.sums)
rc=0; [ -f "$LP_OUT/logs/failed.txt" ] && { rc=1; log "FAILED: $(tr '\n' ' ' < "$LP_OUT/logs/failed.txt")"; }
ls -l "$PACK"; log "end rc=$rc"; exit $rc
