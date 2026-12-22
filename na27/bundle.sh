#!/usr/bin/env bash
# bundle.sh <name> <glob prefix ...>: one archive of finished result files from out/pack/m, plus logs
R=/mnt/local/aiskylimit_new_nothingnew_2/na27/out; N=$1; shift
cd "$R/pack/m" || exit 0
L=(); for g in "$@"; do for f in $g*.gz; do [ -f "$f" ] && L+=("$f"); done; done
mkdir -p "$R/pack/t"; tar -cf "$R/pack/t/$N.tar.tmp" "${L[@]}" && gzip -1 -c "$R/pack/t/$N.tar.tmp" > "$R/pack/t/$N.tar.gz" && rm -f "$R/pack/t/$N.tar.tmp"
echo "files ${#L[@]}"; ls -l "$R/pack/t/$N.tar.gz"; sha256sum "$R/pack/t/$N.tar.gz"
tail -n 4 "$R/r1/logs/main.log"; exit 0
