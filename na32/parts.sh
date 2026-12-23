#!/usr/bin/env bash
# parts.sh <run id>: cut our own packed results into pieces (CPU only)
set -euo pipefail
cd "/mnt/local/aiskylimit_new_nothingnew_2/na27/out/pack/${1:?run id}"
rm -f part.*; split -b 17500000 -d all.tar.gz part.
sha256sum all.tar.gz part.* | tee part.sums; ls -l
