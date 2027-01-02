#!/usr/bin/env bash
# Dung job sbr-po dang chay: chi nhung tien trinh project_commands.sh chay trong chinh folder nay. Khong dung toi project khac.
cd "$(dirname "${BASH_SOURCE[0]}")" && here="$(pwd -P)" || exit 1
for p in $(pgrep -f 'project_commands\.sh'); do
  [ "$(readlink "/proc/$p/cwd" 2>/dev/null)" = "$here" ] && kill -TERM "$p" 2>/dev/null && echo "Dung sbr-po, pid $p"
done
# project_commands.sh tu tat vLLM va train cua no roi moi nha khoa nay
if flock -w 120 .lock true; then echo "sbr-po da dung"; else echo "ERROR: sbr-po chua dung sau 120 giay"; exit 1; fi
