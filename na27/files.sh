#!/usr/bin/env bash
# models/judge was saved as a plain file; turn it into the expected folder. Nothing is deleted.
R=${1:-/mnt/local/aiskylimit_new_nothingnew_2/na27}
H=$(cd "$(dirname "$0")" && pwd)
M=$R/models/judge; T=$R/models/judge.new
if [ -f "$M" ] && [ ! -L "$M" ]; then
  mkdir "$T" || exit 0
  cp "$H/params.json" "$T/params.json"
  ln -s "$R/x/b1" "$T/tekken.json"; ln -s "$R/x/b2" "$T/config.json"; ln -s "$R/x/b3" "$T/generation_config.json"
  mv -n "$M" "$T/consolidated.safetensors" && mv -T "$T" "$M" && echo "folder built"
else echo "models/judge is not a plain file: nothing done"; fi
ls -laL "$M"
sleep "${W:-100}"
tail -n 4 "$R/out/r1/logs/main.log" "$R/out/r1/logs/judge_files.log" 2>&1
exit 0
