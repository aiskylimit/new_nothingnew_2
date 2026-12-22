#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
export LP_OUT=$OUT
PY=python
mkdir -p "$OUT"/{logs,manifest/attempts,prompts} "$LP_BASE/vords"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start code=$PWD gpu=${CUDA_VISIBLE_DEVICES:-} lanes=${LP_LANES:-}"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES:-0}" 2>/dev/null | tr -d ' ')
if [ "${U:-0}" -gt 10000 ]; then log "gpu ${CUDA_VISIBLE_DEVICES:-} already holds ${U} MiB: not starting"; exit 1; fi
$PY -c "import sys, torch, vllm, transformers; print('env', sys.version.split()[0], torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.device_count())" || exit 1
$PY -c "import importlib.metadata as m; print('\n'.join(sorted(d.metadata['Name'] + '==' + d.version for d in m.distributions())))" > "$OUT/manifest/pip_freeze.txt"
$PY verify.py || { log "files not ready"; exit 1; }
$PY prep.py >> "$OUT/logs/prep.log" 2>&1 || { log "prep failed"; tail -20 "$OUT/logs/prep.log"; exit 1; }
log "prep ok"
pids=()
for m in ouro26 ouro14; do
  f=$LP_BASE/vords/$m.npy
  $PY -c "from common import check_vord; check_vord('$m')" 2>/dev/null && continue
  OPENBLAS_CORETYPE=Haswell $PY vord.py "$LP_BASE/models/$m" "$f" >> "$OUT/logs/vord_$m.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]:-}"; do [ -z "$p" ] || wait "$p" || { log "order build failed"; tail -5 "$OUT"/logs/vord_*.log; exit 1; }; done
for m in ouro26 ouro14; do $PY -c "from common import check_vord; check_vord('$m')" || { sha256sum "$LP_BASE"/vords/*.npy; exit 1; }; done
log "orders ok"
[ "${ONLY_SETUP:-}" = 1 ] && { log "setup only: done"; exit 0; }
[ -f "$OUT/manifest/deadline.json" ] || $PY -c "import json,time; t=time.time(); json.dump({'t0': t, 't0_utc': time.strftime('%FT%TZ', time.gmtime(t)), 'stop_h': float('${LP_STOP_H:-19}')}, open('$OUT/manifest/deadline.json','w'))" || exit 1
GUARD=$($PY -c "import json; from common import code_digest, run_flags; print(code_digest() + ' ' + json.dumps(run_flags(), sort_keys=True))") || exit 1
CF=$OUT/manifest/core_code.txt
if [ -f "$CF" ]; then [ "$(cat "$CF")" = "$GUARD" ] || { log "code or flags changed for this run id"; exit 1; }; else echo "$GUARD" > "$CF"; fi
sha256sum *.py pipeline.sh "$LP_BASE"/vords/* > "$OUT/manifest/attempts/$(date -u +%Y%m%dT%H%M%SZ)_code_sha256.txt"
( while sleep 900; do $PY pack.py > /dev/null 2>&1; done ) & PK=$!
$PY queue_run.py; rc=$?
kill "$PK" 2>/dev/null
$PY pack.py
log "end rc=$rc"
exit $rc
