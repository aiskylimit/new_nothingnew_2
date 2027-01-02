#!/usr/bin/env bash
# Dung job arot dang chay. CHI dung: (1) project_commands*.sh chay trong folder ten arot, (2) tien trinh cua dung moi truong Python cua arot.
# Khong dung toi sbr-po, na27, gpu-guard hay project khac.
PY="${AROT_VENV:-/mnt/local/uvenvs/arot}/bin/python"
find_pids() {
  local d p a
  for d in /proc/[0-9]*; do
    p="${d#/proc/}"
    { mapfile -d '' -t a < "$d/cmdline"; } 2>/dev/null || continue
    [ "${#a[@]}" -gt 0 ] || continue
    if [ "${a[0]}" = "$PY" ]; then echo "$p"
    elif [[ "${a[0]##*/}" = bash && "${a[1]##*/}" == project_commands*.sh && "$(readlink "$d/cwd" 2>/dev/null)" == */arot ]]; then echo "$p"; fi
  done
}
P="$(find_pids)"
if [ -z "$P" ]; then echo "Khong co job arot nao dang chay"; else
  for p in $P; do echo "Dung arot: $p $(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-150)"; done
  kill -TERM $P 2>/dev/null
  for _ in $(seq 30); do P="$(find_pids)"; [ -z "$P" ] && break; sleep 1; done
  [ -z "$P" ] || { kill -KILL $P 2>/dev/null; sleep 2; }
  [ -z "$(find_pids)" ] && echo "arot da dung" || { echo "ERROR: arot chua dung het"; exit 1; }
fi
echo "Con lai tren GPU 0 va 1 (cua nguoi khac, khong dung toi):"
nvidia-smi -i 0,1 --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv,noheader || true
