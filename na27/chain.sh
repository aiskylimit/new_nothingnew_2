#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start $PWD"
source /mnt/local/uvenvs/na27/bin/activate || { log "no environment"; log "end rc=1"; exit 1; }
python - > "$LP_OUT/logs/versions.txt" 2>&1 <<'P'
from importlib.metadata import distributions
print('\n'.join(sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions()})))
P
(cd "$LP_BASE/out/r7/g" && printf "%s\n" "22e6cb729f386e99e90f9ee9fc9115ac8614e837a6a45e1545ea99fcb26aff1a  ouro26/own.jsonl" "52e1463ee18edad0e25edd23dd040a5a66d1fe94f89e6641ae59f4c56b9f0fd5  ouro14/own.jsonl" | sha256sum -c) || { log "source files wrong"; log "end rc=1"; exit 1; }
rc=0
for m in ouro14 ouro26; do
  for t in 1 2; do
    log "$m: start try=$t"; python s1.py --model "$m" >> "$LP_OUT/logs/$m.log" 2>&1; r=$?; log "$m: rc=$r"
    [ $r = 0 ] && break; tail -n 5 "$LP_OUT/logs/$m.log" | cut -c1-300; sleep 20
  done
  grep -h 'sampler check\|pairs' "$LP_OUT/logs/$m.log" | tail -n 2; [ $r = 0 ] || rc=1
done
(cd "$LP_OUT" && tar -czf "$PACK/all.tar.gz.tmp" k logs && mv "$PACK/all.tar.gz.tmp" "$PACK/all.tar.gz"; cd "$PACK" && rm -f part.* && split -b 17500000 -d all.tar.gz part. && sha256sum all.tar.gz part.* > part.sums; ls -l)
log "end rc=$rc"; exit $rc
