#!/usr/bin/env bash
R=${1:?root}; S=$R/out/share; mkdir -p "$S"; idle=0
one() {
  local r f
  for r in r31 r32 r34 r35 r36 r37 r38 r39 r40 r41 r42 r43 r44 r45; do
    for f in "$R/out/$r"/logs/*; do case "$f" in *.pt) ;; *) [ -f "$f" ] && [ "$(stat -c %s "$f")" -lt 5000000 ] && cp -p "$f" "$S/${r}_$(basename "$f")" ;; esac; done
    if [ $r = r45 ]; then
      (cd "$R/out/$r" && T="$S/.t$r.$$" && for x in a b c d; do
        case $x in a) L=$(ls k/ouro14/*.jsonl | grep -vE '_(mt|gp|sv|as|ma)_4|_(he|mb|ife|mm|tq|arcc|arce|hs|wg|pi|cs|ob|bq)_4'); N=k ;; b) L=$(ls k/ouro14/*.jsonl | grep -E '_(mt|gp|sv|as|ma)_4'); N=k2 ;; c) L=$(ls k/ouro26/*.jsonl 2>/dev/null); N=k3 ;; d) L=$(ls k/ouro14/*_{he,mb,ife,mm,tq,arcc,arce,hs,wg,pi,cs,ob,bq}_4.jsonl 2>/dev/null); N=k4 ;; esac
        [ -n "$L" ] && tar -czf "$T" $L && mv "$T" "$S/${r}_$N.tgz"; done)
      continue
    fi
    [ -d "$R/out/$r/k" ] && (cd "$R/out/$r" && tar --exclude="*.tmp" --exclude="*.pt" -czf "$S/.t$r.$$" k 2>/dev/null; mv "$S/.t$r.$$" "$S/${r}_k.tgz")
  done
  for f in "$R"/out/r32/big/ouro14/{plain,drop}-25000_10[123].pt; do
    [ -s "$f" ] && [ ! -e "$S/p_$(basename "$f" .pt).00" ] && /mnt/local/uvenvs/na27/bin/python -c 'import sys, torch; s = torch.load(sys.argv[1], weights_only=False)[0]; torch.save([x.to(torch.bfloat16) for x in s], sys.argv[2])' "$f" "$S/.p.$$" && split -b 20000000 -d "$S/.p.$$" "$S/p_$(basename "$f" .pt)."; rm -f "$S/.p.$$"
  done
}
while :; do
  one
  if flock -n "$R/r31.lock" true && flock -n "$R/r32.lock" true && flock -n "$R/r34.lock" true && flock -n "$R/r35.lock" true && flock -n "$R/r36.lock" true && flock -n "$R/r37.lock" true && flock -n "$R/r38.lock" true && flock -n "$R/r39.lock" true && flock -n "$R/r40.lock" true && flock -n "$R/r41.lock" true && flock -n "$R/r42.lock" true && flock -n "$R/r43.lock" true && flock -n "$R/r44.lock" true && flock -n "$R/r45.lock" true; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 3 ] && break
  sleep 300
done
one
