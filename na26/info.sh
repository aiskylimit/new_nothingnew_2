#!/bin/bash
# provenance info for the na26 run (read-only except pull/freeze_na26b.txt)
B=/mnt/local/aiskylimit_new_nothingnew_2/na26
cd "$B" || exit 1
PY=/mnt/local/uvenvs/na26b/bin/python
echo "== repo head $(git -C .. log -1 --format='%h %ad' --date=iso-strict)"
( uv pip freeze --python "$PY" 2>/dev/null || "$PY" -m pip freeze 2>/dev/null ) > pull/freeze_na26b.txt
echo "== freeze lines $(wc -l < pull/freeze_na26b.txt)"
grep -iE "^(torch|vllm|transformers|kernels|protobuf|sentencepiece|tokenizers|numpy)==" pull/freeze_na26b.txt
echo "== logs dir"; ls -l --time-style=+%FT%T logs
for f in logs/metrics*.log; do echo "== $f"; head -8 "$f"; echo ...; tail -4 "$f"; done
for f in logs/*B_*.log; do echo "== $f"; ls -l --time-style=+%FT%T "$f"; tail -6 "$f"; done
echo "== base eval files"; ls -l --time-style=+%FT%T out/eval/B_*.jsonl
