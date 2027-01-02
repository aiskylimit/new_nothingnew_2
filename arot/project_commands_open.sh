#!/usr/bin/env bash
# PHUONG PHAP: viet dong sach, cham mo sach (src/open_book.py), xuat phat tu DiSPaT vong cuoi. Chi chay mot phuong phap nay.
# DiSPaT (baseline) KHONG train lai: dung model va diem co san cua lan chay r3 (project_commands_paper.sh). Thieu thi bao loi va dung.
# Moi GPU mot nua du lieu, cac bo tren cung GPU chay cung luc. Mot bo tham so cho moi bo du lieu.
# Chay lai dung lenh cu: bo da xong duoc bo qua, bo dang do lam lai tu dau. Dung job: bash ./stop.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${GPU0_JOBS=ecoli:dispat seismic:dispat}"
: "${GPU1_JOBS=vifd:dispat lymphography:dispat}"   # vifd nang nhat, di cung bo nhe nhat
: "${JOBS_PER_GPU:=2}"
: "${MIN_FREE_MB:=80000}"          # GPU con trong it hon muc nay thi khong chay (tranh dung cho nguoi khac)
: "${OPEN_ARGS:=}"                 # them tham so, vi du "--arms open_sp,open_more,closed" de chay doi chung
AROT_BASE="${AROT_BASE:-/mnt/local/${PROJECT_NAME:-aiskylimit_new_nothingnew_2}/arot}"
PY="${AROT_VENV:-/mnt/local/uvenvs/arot}/bin/python"
[ -x "$PY" ] || { echo "ERROR: khong co moi truong $PY. Chay job '#i arot.txt' truoc."; exit 1; }
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX || true
export AROT_CHILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 WANDB_DISABLED=true WANDB_MODE=disabled
export HF_HOME="$AROT_BASE/.cache/huggingface" XDG_CACHE_HOME="$AROT_BASE/.cache" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC="$PWD/src" W="$AROT_BASE/work/main" O="$AROT_BASE/output/open_book" LOG="$AROT_BASE/output/arot.log" ZIP="$AROT_BASE/output/download.zip"
mkdir -p "$O"
exec 8> "$O/run.lock"
flock -n 8 || { echo "Dang co lenh khac chay open_book"; exit 3; }
exec > >(tee -a "$LOG" 8>&-) 2>&1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "===== open_book | GPU 0: $GPU0_JOBS | GPU 1: $GPU1_JOBS ====="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,power.draw --format=csv || true

last() { [ "$1" = lymphography ] && echo 0 || echo 3; }   # vong cuoi cua DiSPaT
find_init() { if [ "$2" = sft ]; then echo "$W/runs/$1/seed42/sft/models/anollm_lr5e-05_standard_smolLM360_test"; else compgen -G "$W/runs/$1/seed42/dispat_paper/models/*_iter$(last "$1")_*_spin" | head -1; fi; }
find_score() { if [ "$2" = sft ]; then echo "$AROT_BASE/output/analyze/scores/$1/seed42/sft.npz"; else echo "$AROT_BASE/output/analyze/scores/$1/seed42/dispat_paper_r$(last "$1").npz"; fi; }
bad=0
for j in $GPU0_JOBS $GPU1_JOBS; do
  i="$(find_init "${j%%:*}" "${j##*:}" || true)"; s="$(find_score "${j%%:*}" "${j##*:}")"
  [ -s "$i/model.safetensors" ] && [ -s "$s" ] || { echo "ERROR: $j thieu model ($i) hoac diem ($s)"; bad=1; }
done
[ "$bad" = 0 ] || { echo "Model r3 khong con tren server: phai chay lai arot/project_commands_paper.sh truoc."; ls "$W/runs" 2>/dev/null || true; exit 1; }
for g in ${GPU0_JOBS:+0} ${GPU1_JOBS:+1}; do
  free="$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  [ "$free" -ge "$MIN_FREE_MB" ] || { echo "ERROR: GPU $g chi con $free MiB trong, can $MIN_FREE_MB. Dang dung GPU:"; nvidia-smi -i "$g" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true; exit 1; }
done

one() {  # $1 GPU, $2 bo:model
  local d="${2%%:*}" m="${2##*:}" n="${2/:/_}" p rc=0
  [ -s "$O/$n.json" ] && { say "$n: da xong, bo qua"; return 0; }
  say "GPU $1: bat dau $n"
  cd "$W"
  CUDA_VISIBLE_DEVICES="$1" "$PY" "$SRC/open_book.py" --init "$(find_init "$d" "$m")" --closed_scores "$(find_score "$d" "$m")" \
    --dataset "$d" --data_dir "$AROT_BASE/work/dataset" --out "$O" --name "$n" --save "$W/runs/$d/seed42/open_book_$m" $OPEN_ARGS > "$O/$n.log" 2>&1 8>&- &
  p=$!
  trap 'kill -TERM '"$p"' 2>/dev/null; exit 143' TERM INT
  wait "$p" || rc=$?
  grep "^\[" "$O/$n.log" || true
  [ "$rc" = 0 ] || { say "LOI $n (ma $rc):"; tail -n 20 "$O/$n.log"; return 1; }
  flock "$O/report.lock" "$PY" "$SRC/open_book_report.py" "$O" "$ZIP" "$LOG" > /dev/null || true   # moi bo xong la co ngay ket qua de tai
}
lane() { local g="$1" r=0 j; shift; for j in "$@"; do one "$g" "$j" || r=1; done; return $r; }
pids=()
split() {  # chia viec cua mot GPU thanh JOBS_PER_GPU hang chay song song
  local g="$1" k i part a; shift; a=("$@")
  for ((k = 0; k < JOBS_PER_GPU; k++)); do
    part=(); for ((i = k; i < ${#a[@]}; i += JOBS_PER_GPU)); do part+=("${a[i]}"); done
    [ ${#part[@]} = 0 ] || { lane "$g" "${part[@]}" & pids+=($!); }
  done
}
mon=
trap 'for p in "${pids[@]}" $mon; do kill -TERM "$p" 2>/dev/null; done; wait "${pids[@]}" 2>/dev/null; say "DA DUNG"; exit 143' TERM INT
split 0 $GPU0_JOBS
split 1 $GPU1_JOBS
# 10 phut mot lan: cong suat va bo nho. % su dung khong dang tin vi gpu-guard giu 100%
( exec 8>&-; s=; trap 'kill $s 2>/dev/null; exit 0' TERM INT; while :; do sleep 600 > /dev/null 2>&1 & s=$!; wait $s; say "GPU: $(nvidia-smi -i 0,1 --query-gpu=index,power.draw,memory.used --format=csv,noheader | tr '\n' '|')"; done ) & mon=$!
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$mon" 2>/dev/null || true
flock "$O/report.lock" "$PY" "$SRC/open_book_report.py" "$O" "$ZIP" "$LOG" || rc=1
echo "Tai ve: #2 -f-$LOG,$ZIP +a"
[ $rc = 0 ] && say "ALL DONE (open_book)" || { say "CO VIEC LOI, chay lai dung lenh cu"; exit 1; }
