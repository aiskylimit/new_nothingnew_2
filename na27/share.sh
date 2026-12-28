#!/usr/bin/env bash
R=${1:?root}; S=$R/out/share; mkdir -p "$S"; idle=0
one() {
  local r f
  for r in r31 r32 r34 r35 r36 r37 r38 r39 r40 r41 r42 r43 r44 r45; do
    for f in "$R/out/$r"/logs/*; do case "$f" in *.pt) ;; *) [ -f "$f" ] && [ "$(stat -c %s "$f")" -lt 5000000 ] && cp -p "$f" "$S/${r}_$(basename "$f")" ;; esac; done
    [ -d "$R/out/$r/k" ] && (cd "$R/out/$r" && tar --exclude="*.tmp" --exclude="*.pt" -czf "$S/.t$r.$$" k 2>/dev/null; mv "$S/.t$r.$$" "$S/${r}_k.tgz")
  done
}
while :; do
  one
  if flock -n "$R/r31.lock" true && flock -n "$R/r32.lock" true && flock -n "$R/r34.lock" true && flock -n "$R/r35.lock" true && flock -n "$R/r36.lock" true && flock -n "$R/r37.lock" true && flock -n "$R/r38.lock" true && flock -n "$R/r39.lock" true && flock -n "$R/r40.lock" true && flock -n "$R/r41.lock" true && flock -n "$R/r42.lock" true && flock -n "$R/r43.lock" true && flock -n "$R/r44.lock" true && flock -n "$R/r45.lock" true; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 3 ] && break
  sleep 300
done
one
