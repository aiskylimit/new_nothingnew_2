#!/usr/bin/env bash
# AROT: so 4 phuong phap SFT train tiep, DiSPaT, AROT (cua thay, da sua), OT self-play tren SmolLM-360M, 11 bo du lieu, seed 42. Offline hoan toan.
#   bash project_commands.sh                chuan bi du lieu -> kiem tra -> chay thu -> chay that ca 4 phuong phap -> bao cao
#   bash project_commands_{sft,dispat,arot,otsp}.sh      chi mot phuong phap
#   bash project_commands.sh analyze|report                   phan tich / viet lai bao cao voi nhung gi dang co
# Bi dung giua chung (het gio, loi): chay lai dung lenh cu, phan da xong duoc bo qua, phan dang train tiep tuc tu ban luu gan nhat.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$PWD"

# ===================== CAI DAT (sua truc tiep o day) =====================
# So GPU theo nvidia-smi. Mac dinh 2 GPU, moi GPU 2 phuong phap, ca 4 chay cung luc.
# Khong can them dau & hay wait: src/run.py tu mo cac viec song song. Moi phuong phap co the dung nhieu GPU, vi du GPU_DISPAT=1,2
# Don tat ca vao mot GPU: dat bien GPU, vi du GPU=0
: "${GPU_SFT:=${GPU:-0}}"
: "${GPU_OTSP:=${GPU:-0}}"
: "${GPU_AROT:=${GPU:-1}}"
: "${GPU_DISPAT:=${GPU:-1}}"
: "${JOBS_PER_GPU:=1}"              # so viec cung luc cho moi phuong phap tren moi GPU
: "${SHARE_IDLE_GPU:=1}"            # 1: phuong phap het viec thi giup phuong phap khac
: "${MIN_FREE_MB:=80000}"           # GPU con trong it hon muc nay thi khong chay (tranh dung cho nguoi khac)
: "${DATASETS:=table1}"             # table1 = du 11 bo; small = bo fakejob; hoac ten: vifd ecoli lymphography ...
: "${SEEDS:=42}"                    # them seed: "42 43 44"; ket qua da co duoc giu nguyen
: "${METHODS:=sft_cont dispat arot otsp}"
: "${ABLATION_DATASETS:=vifd ecoli}" # chay them arot_flat, arot_orig, otsp_flat o seed dau
: "${AROT_BETA:=0.5}"
: "${DISPAT_PAPER_BS:=}"            # cho dispat_paper va arot_w: doi batch phai doan, vi du "vifd=4 seismic=2"
: "${AROT_PUSH:=1.0}"               # arot_w: luc day so voi luc hoc hang that. Nen thu 0.3, 1, 2; tu 3 tro len de day qua tay
: "${AROT_KAPPA:=20}"               # arot_w: do than trong, lon hon thi day it hon. Nen thu 10, 20, 50
: "${AROT_K:=20}"                   # arot_w: hang gan thu k dinh ban kinh lay bang chung
: "${AROT_RHO:=0.8}"                # arot_w: 1 = tim hang giong theo cot lien quan, 0 = moi cot nhu nhau
: "${OTSP_M:=0.1}"                  # OT self-play: hang gia bi day xuong toi da bao nhieu (log ti le moi token, trung binh)
: "${FP32:=0}"                      # 0: trong so bf16 nhu code DiSPaT
: "${KEEP_CKPT:=first}"             # sau khi phan tich xong giu checkpoint cuoi cua: first = seed dau | final = moi seed | all = ca cac vong | none
: "${VLLM_MEM:=0.15}"               # phan bo nho GPU cho vLLM khi sinh hang gia
: "${SNAP_SEC:=600}"                # khi dang train, cu ngan nay giay luu mot ban de chay tiep
# =========================================================================

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
VENV="${AROT_VENV:-/mnt/local/uvenvs/arot}"
export AROT_BASE="${AROT_BASE:-/mnt/local/${PROJECT_NAME}/arot}"   # phai trung voi download.txt
MODEL="$AROT_BASE/models/SmolLM-360M"
WHAT="${1:-all}"
case "$WHAT" in all|paper|sft|dispat|dispat_paper|arot|arot_w|otsp|analyze|report) ;; *) sed -n '2,6p' "$0"; exit 2 ;; esac

[ -x "$VENV/bin/python" ] || { echo "ERROR: khong co moi truong $VENV. Chay job '#i arot.txt' truoc."; exit 1; }
PY="$VENV/bin/python"
export PATH="$VENV/bin:$PATH"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX || true
export DISPAT_PAPER_BS AROT_PUSH AROT_KAPPA AROT_K AROT_RHO ALL_SEEDS="$SEEDS" GPU_SFT GPU_DISPAT GPU_AROT GPU_OTSP OTSP_M JOBS_PER_GPU SHARE_IDLE_GPU DATASETS SEEDS METHODS ABLATION_DATASETS AROT_BETA FP32 KEEP_CKPT VLLM_MEM SNAP_SEC
export USER="${USER:-arot}" LOGNAME="${LOGNAME:-${USER:-arot}}"   # vLLM can ten nguoi dung, trong container co the khong co
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export WANDB_MODE=disabled WANDB_DISABLED=true VLLM_HOST_IP=127.0.0.1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME="$AROT_BASE/.cache/huggingface" VLLM_CACHE_ROOT="$AROT_BASE/.cache/vllm" XDG_CACHE_HOME="$AROT_BASE/.cache" MPLCONFIGDIR="$AROT_BASE/.cache/mpl"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
A="$AROT_BASE/output/analyze"
W="$AROT_BASE/work"
mkdir -p "$A/logs" "$A/env" "$W" "$AROT_BASE/.cache"
exec > >(tee -a "$A/logs/console_$WHAT.log") 2>&1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
D="$AROT_BASE/output/download"
on_exit() {
  local rc=$?
  if [ $rc -eq 0 ]; then say "ALL DONE ($WHAT)"; else say "CHUA XONG ($WHAT, ma $rc). Chay lai dung lenh cu de tiep tuc."; fi
  local z
  if [ -f "$D.zip" ]; then
    echo "Tai ve (moi file duoi 20 MB):"
    for z in "$D.zip" "$D"_extra_*.zip; do [ -f "$z" ] && echo "#2 -f-$z +a"; done
  elif [ -f "$AROT_BASE/output/smoke_download.zip" ]; then
    echo "Neu loi o buoc chay thu, tai ve: #2 -f-$AROT_BASE/output/smoke_download.zip +a"
  fi
  sleep 1
}
trap on_exit EXIT

# Tien trinh con chay nen + wait, de khi job bi dung (TERM) thi chuyen lenh dung toi Python ngay
CHILD=
trap '[ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null && wait "$CHILD"; exit 143' TERM INT
run() { "$@" & CHILD=$!; local rc=0; wait "$CHILD" || rc=$?; CHILD=; return $rc; }

say "AROT $WHAT | GPU sft=$GPU_SFT dispat=$GPU_DISPAT arot=$GPU_AROT otsp=$GPU_OTSP | seed $SEEDS | bo $DATASETS | $AROT_BASE"
if [ "$WHAT" = report ]; then run "$PY" src/run.py --method report; exit 0; fi

# ---------- 0. Kiem tra dau vao
[ -s "$MODEL/model.safetensors" ] && [ -s "$MODEL/tokenizer.json" ] || { echo "ERROR: thieu $MODEL. Chay job '#d' voi arot/download.txt truoc."; exit 1; }
case "$WHAT" in sft) GPUS="$GPU_SFT" ;; dispat|dispat_paper) GPUS="$GPU_DISPAT" ;; arot|arot_w|analyze) GPUS="$GPU_AROT" ;; paper) GPUS="$GPU_DISPAT,$GPU_AROT" ;; otsp) GPUS="$GPU_OTSP" ;; *) GPUS="$GPU_SFT,$GPU_DISPAT,$GPU_AROT,$GPU_OTSP" ;; esac
GPUS="$(echo "$GPUS" | tr ', ' '\n\n' | grep -v '^$' | awk '!s[$0]++')"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true
if [ "$WHAT" = all ] || [ "$WHAT" = paper ]; then  # chay rieng tung lenh thi cac lenh khac cua goi nay co the dang dung chung GPU
  for g in $GPUS; do
    free="$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
    if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_MB" ]; then
      echo "ERROR: GPU $g chi con $free MiB trong (can $MIN_FREE_MB). Doi GPU o dau project_commands.sh, hoac cho GPU trong."; exit 1
    fi
  done
fi
free_gb="$(df -Pk "$AROT_BASE" | awk 'NR==2{print int($4/1048576)}')"
[ "$free_gb" -ge 130 ] || say "CANH BAO: o dia chi con ${free_gb} GB, can khoang 120 GB. Dat KEEP_CKPT=none neu thieu."

# ---------- 1-3. Du lieu, kiem tra, chay thu: moi thu mot lan; lenh chay cung luc se cho nhau o day
FIRST="$(echo "$GPUS" | head -1)"
KEY="$(cat src/*.py "$PY" 2>/dev/null | md5sum | cut -d' ' -f1)"
exec 9> "$W/prepare.lock"
flock 9
if [ "$(cat "$W/data.done" 2>/dev/null || true)" != "$(md5sum data/* | md5sum | cut -c1-32)" ]; then
  say "[1/4] Tao 11 bo du lieu va doi chieu voi Bang 12 cua bai"
  run "$PY" src/prepare_data.py "$AROT_BASE/raw" "$W"
  md5sum data/* | md5sum | cut -c1-32 > "$W/data.done"
fi
if [ "$(cat "$W/check.done" 2>/dev/null || true)" != "$KEY" ]; then
  say "[2/4] Kiem tra GPU, thu vien va cong thuc"
  { date; uname -a; nvidia-smi || true; df -h "$AROT_BASE"; free -g || true; nproc; } > "$A/env/machine.txt" 2>&1 || true
  "$PY" -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.name}=={d.version}' for d in m.distributions())))" > "$A/env/packages.txt"
  for g in $GPUS; do CUDA_VISIBLE_DEVICES="$g" run "$PY" src/check_gpu.py "$g"; done
  mkdir -p "$W/HuggingFaceTB"
  [ -e "$W/HuggingFaceTB/SmolLM-360M" ] || ln -sfn "$MODEL" "$W/HuggingFaceTB/SmolLM-360M"
  (cd "$W" && CUDA_VISIBLE_DEVICES="$FIRST" "$PY" "$ROOT/src/test_core.py")
  echo "$KEY" > "$W/check.done"
fi
case "$WHAT" in paper|dispat_paper|arot_w) SMOKE_WHAT=paper ;; *) SMOKE_WHAT=all ;; esac
KEY="$KEY-$SMOKE_WHAT"
if [ "$(cat "$W/smoke.done" 2>/dev/null || true)" != "$KEY" ] && [ "${SKIP_SMOKE:-0}" != 1 ]; then
  say "[3/4] Chay thu ca quy trinh voi 20 buoc tren 4 bo"
  if [ "$(cat "$W/smoke.key" 2>/dev/null || true)" != "$KEY" ]; then
    rm -rf "$W/smoke" "$AROT_BASE/output/smoke" "$AROT_BASE/output/smoke_download" "$AROT_BASE/output/smoke_download.zip"
    echo "$KEY" > "$W/smoke.key"
  fi
  GPU_SFT="$FIRST" GPU_DISPAT="$FIRST" GPU_AROT="$FIRST" GPU_OTSP="$FIRST" run "$PY" src/run.py --method "$SMOKE_WHAT" --smoke
  echo "$KEY" > "$W/smoke.done"
  rm -rf "$W/smoke/runs"
  say "CHAY THU DAT"
fi
flock -u 9
exec 9>&-

# ---------- 4. Chay that
say "[4/4] Chay that: $WHAT"
run "$PY" src/run.py --method "$WHAT"
