#!/usr/bin/env bash
# keeps one flat folder with the small files of our runs, so that every pull uses the same folder; ends when no run is left
R=${1:?root}; S=$R/out/share; mkdir -p "$S"; idle=0
one() {
  local r f
  for r in r21 r22; do
    for f in "$R/out/$r"/logs/*; do [ -f "$f" ] && [ "$(stat -c %s "$f")" -lt 5000000 ] && cp -p "$f" "$S/${r}_$(basename "$f")"; done
    for f in "$R/out/pack/$r"/*; do case "$f" in *.tmp) ;; *) [ -f "$f" ] && [ "$(stat -c %s "$f")" -lt 24000000 ] && cp -p "$f" "$S/${r}_$(basename "$f")" ;; esac; done
    [ -d "$R/out/$r/k" ] && (cd "$R/out/$r" && tar --exclude='samples*' --exclude='*.tmp' --exclude="*.pt" -czf "$S/.t22" k 2>/dev/null; mv "$S/.t22" "$S/${r}_k.tgz")
  done
}
while :; do
  one
  if flock -n "$R/run.lock" true; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 3 ] && break
  sleep 300
done
one
