#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD"
source /mnt/local/uvenvs/na42/bin/activate || { log "no environment"; log "end rc=1"; exit 1; }
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0)); from transformers import DoryForCausalLM" || { log "end rc=1"; exit 1; }
for t in 1 2 3; do
  log "main: start try=$t"; python d1.py >> "$LP_OUT/logs/d.log" 2>&1; r=$?; log "main: rc=$r"
  [ $r = 0 ] && break; tail -n 6 "$LP_OUT/logs/d.log"; sleep 60
done
(cd "$LP_OUT" && tar -czf "$PACK/all.tar.gz.tmp" k logs && mv "$PACK/all.tar.gz.tmp" "$PACK/all.tar.gz"; cd "$PACK" && sha256sum all.tar.gz > part.sums; ls -l)
log "end rc=$r"; exit $r
