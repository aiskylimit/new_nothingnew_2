#!/bin/bash
# provenance info for the na26 run (read-only except pull/freeze_na26b.txt)
B=/mnt/local/aiskylimit_new_nothingnew_2/na26
cd "$B" || exit 1
PY=/mnt/local/uvenvs/na26b/bin/python
echo "== repo head $(cat ../.git/HEAD 2>/dev/null) $(git -C /mnt/local/aiskylimit_new_nothingnew_2 rev-parse --short HEAD 2>&1 | tail -1)"
"$PY" -c "import importlib.metadata as m, sys; print(sys.executable, sys.version.split()[0]); print(\"\\n\".join(sorted(f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions())))" > pull/freeze_na26b.txt 2>&1
echo "== freeze lines $(wc -l < pull/freeze_na26b.txt)"
grep -iE "^(torch|vllm|transformers|kernels|protobuf|sentencepiece|tokenizers|numpy)==" pull/freeze_na26b.txt
echo "== base eval files"; ls -l --time-style=+%FT%T out/eval/B_*.jsonl
