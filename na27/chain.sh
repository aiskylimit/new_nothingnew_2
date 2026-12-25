#!/usr/bin/env bash
# chain.sh <run id>
set -uo pipefail
cd "$(dirname "$0")"; RID=$1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD $RID"
source /mnt/local/uvenvs/na27/bin/activate || { log "no environment"; log "end rc=1"; exit 1; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" | tr -d ' '; }
for i in $(seq 40); do U=$(used); [ "${U:-0}" -lt 10000 ] && break; sleep 15; done
[ "${U:-0}" -lt 10000 ] || { log "gpu holds ${U} MiB: not starting"; log "end rc=1"; exit 1; }
rm -f "$LP_OUT/logs/failed.txt"
python -c "import importlib.metadata as m; print(*sorted(f'{d.name}=={d.version}' for d in m.distributions()), sep=chr(10))" > "$LP_OUT/logs/versions.txt" 2>&1
lane() {
  local s=$1 m=$2 t r=0
  for t in 1 2; do
    log "$m: start try=$t"; python "$s" --model "$m" >> "$LP_OUT/logs/${m}_k.log" 2>&1; r=$?
    log "$m: rc=$r"; [ $r = 0 ] && break; tail -n 4 "$LP_OUT/logs/${m}_k.log" | cut -c1-300; sleep 20
  done
  [ $r = 0 ] || echo "$m" >> "$LP_OUT/logs/failed.txt"
}
case $RID in
  r19) lane f1.py dense14 & lane f1.py dense26 & ;;
  r20) lane q20.py ouro14 & ;;
  *) log "unknown run"; log "end rc=1"; exit 1 ;;
esac
wait
(cd "$LP_OUT" && tar -czf "$PACK/all.tar.gz.tmp" k logs && mv "$PACK/all.tar.gz.tmp" "$PACK/all.tar.gz"; cd "$PACK" && sha256sum all.tar.gz > part.sums; ls -l)
rc=0; [ -f "$LP_OUT/logs/failed.txt" ] && { rc=1; log "FAILED: $(tr '\n' ' ' < "$LP_OUT/logs/failed.txt")"; }
log "end rc=$rc"; exit $rc
