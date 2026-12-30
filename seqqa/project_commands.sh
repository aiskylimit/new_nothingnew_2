#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# ===== SUA =====
TEN="seqqa"
GPU_MOI_RUN=1
GPU_TOI_DA=2        # 1 hoac 2
GPU_CO_DINH="2 3"   # de "" thi tu do GPU trong
RUN_MOI_GPU=2       # so run chay cung luc tren mot GPU; moi run dung toi da khoang 65 GB
CAN_CO="models/Qwen3-4B-Base/config.json data/wikitext/train-00000-of-00001.parquet data/gsm8k/train-00000-of-00001.parquet data/compose-cl"
# Xep theo muc quan trong: bi cat giua chung thi phan da xong van dung duoc
RUNS="base
lq_real_50 rq_real_50 lq_real_v2_50 rq_real_v2_50 lq_full_50 rq_full_50
lq_replay_20 rq_replay_20 lq_text_20 rq_text_20
lq_replay_lr1e-4_20 rq_replay_lr1e-4_20 lq_replay_lr2e-4_20 rq_replay_lr2e-4_20
lq_replay_ce_20 rq_replay_ce_20
two_lq_plain two_lq_text two_lq_rand two_sq_plain two_sq_text two_sq_rand
lq_none_20 rq_none_20 lq_none_lr1e-4_20 rq_none_lr1e-4_20"
RUNS="${CHI_CHAY:-$RUNS}"

mot_run() {
  local run=$1 gpu=$2 loai
  case "$run" in
    base) loai=base ;;
    two_*) loai=two ;;
    *) loai=${run#*_}; loai=${loai%_*}; loai=${loai%_lr*} ;;
  esac
  [ -f "$OUT/done/ok_$loai" ] || { echo "LOI: bo $run vi chay thu $loai bi hong"; return 1; }
  buoc "$run" "$gpu" python run.py --run "$run" --out "$OUT"
}
# ===============

export SMOKE="${SMOKE:-0}"
OUT=.
[ "$SMOKE" = 1 ] && OUT=smoke
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/done"
LOG="$OUT/logs/job_$(date +%Y%m%d_%H%M%S).log"
exec 3>&1
exec > >(trap '' TERM INT; exec tee -a "$LOG" >&3) 2>&1

tong_hop() {
  python3 - "$OUT/results" $RUNS <<'PY'
import glob, json, os, sys
rows = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    try:
        d = json.load(open(f))
        rows[os.path.basename(f)[:-5]] = d if isinstance(d, dict) else {"loi": "khong phai dict"}
    except ValueError:
        rows[os.path.basename(f)[:-5]] = {"loi": "json hong"}
print("\n===== TONG HOP KET QUA (%d run) =====" % len(rows))
cols = []
for d in rows.values():
    cols += [k for k in d if k not in cols]
fmt = lambda v: "-" if v is None else "%.4f" % v if isinstance(v, float) else str(v)
table = [["run"] + cols] + [[n] + [fmt(d.get(c)) for c in cols] for n, d in rows.items()]
w = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
for r in table:
    print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())
thieu = [r for r in sys.argv[2:] if r not in rows]
if thieu:
    print("THIEU KET QUA: " + " ".join(thieu))
print("===== HET BANG =====")
PY
}

ket_thuc() {
  local ma=$? con
  trap - EXIT TERM INT
  con="$(jobs -p)"
  [ -n "$con" ] && kill $con 2>/dev/null
  tong_hop
  if [ "$ma" -eq 0 ]; then echo "XONG TAT CA $(date '+%F %T')"
  else echo "CHUA XONG (ma $ma) $(date '+%F %T'). Chay lai dung lenh cu de tiep tuc."; fi
  exec 1>&3 2>&3
  sleep 1
  exit "$ma"
}

loi() { echo "LOI: $*"; exit 1; }
ngu() { sleep "$1" & wait $!; }

# buoc <ten-buoc> <gpu> <lenh...>: xong roi thi bo qua, log gan ten buoc
buoc() {
  local ten=$1 gpu=$2 pid ma; shift 2
  if [ -f "$OUT/done/$ten" ]; then echo "BO QUA (da xong): $ten"; return 0; fi
  echo "BAT DAU $ten | GPU $gpu | $(date '+%F %T') | $*"
  CUDA_VISIBLE_DEVICES="$gpu" "$@" > >(trap '' TERM INT; exec sed -u "s/^/[$ten] /") 2>&1 &
  pid=$!
  trap "kill $pid 2>/dev/null; exit 143" TERM
  wait "$pid"; ma=$?
  trap 'exit 143' TERM
  if [ "$ma" -ne 0 ]; then echo "LOI: $ten dung voi ma $ma"; return "$ma"; fi
  touch "$OUT/done/$ten"
  echo "XONG $ten | $(date '+%F %T')"
}

mau_gpu() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' '; }

# Chon GPU trong: ca 3 lan do deu dung <= 2000 MiB va <= 5% tai. Chua du thi cho toi CHO_PHUT phut.
chon_gpu() {
  local toi_da=$1 f="$OUT/logs/gpu_do.csv" han lan trong n
  han=$(( $(date +%s) + ${CHO_PHUT:-20} * 60 ))
  while :; do
    mau_gpu > "$f"
    for lan in 2 3; do ngu "${DO_GIAY:-10}"; mau_gpu >> "$f"; done
    trong=$(awk -F, -v chophep=",${CUDA_VISIBLE_DEVICES:-}," '
      !($1 in c) { c[$1] = 0; ds[++k] = $1 }
      $2 + 0 <= 2000 && $3 + 0 <= 5 { c[$1]++ }
      END { for (i = 1; i <= k; i++) if (c[ds[i]] == 3 && (chophep !~ /^,[0-9]/ || index(chophep, "," ds[i] ","))) printf "%s ", ds[i] }' "$f")
    n=$(echo $trong | wc -w | tr -d ' ')
    echo "GPU trong: ${trong:-khong co} | can it nhat $GPU_MOI_RUN, dung toi da $toi_da | $(date '+%T')"
    if [ "$n" -ge "$GPU_MOI_RUN" ]; then
      [ "$n" -gt "$toi_da" ] && n=$toi_da
      n=$(( n - n % GPU_MOI_RUN ))
      GPUS=$(echo $trong | cut -d' ' -f1-"$n")
      return 0
    fi
    if [ "$(date +%s)" -ge "$han" ]; then echo "index,MiB,tai%:"; mau_gpu; return 1; fi
    ngu 60
  done
}

bo_nho() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | head -1; }

# GPU da chi dinh: cho toi CHO_PHUT phut de GPU nao cung con trong du mot run (71000 MiB), het gio thi chi dung GPU du cho
doi_gpu() {
  local muon="$*" han g mem du
  han=$(( $(date +%s) + ${CHO_PHUT:-20} * 60 ))
  while :; do
    du=""
    for g in $muon; do
      mem=$(bo_nho "$g")
      [ "${mem:-0}" -ge 71000 ] && du="${du:+$du }$g"
    done
    echo "GPU chi dinh: $muon | du bo nho: ${du:-khong co} | $(date '+%T')"
    if [ "$du" = "$muon" ] || [ "$(date +%s)" -ge "$han" ]; then break; fi
    ngu 60
  done
  echo "index,MiB,tai%:"; mau_gpu
  GPUS=$du
  [ -n "$du" ]
}

# Moi nhom GPU lay run ke tiep trong hang doi; mot run hong khong lam dung cac run khac
tho() {
  local gpu=$1 r ma=0
  for r in $RUNS; do
    [ -f "$OUT/done/run_$r" ] && continue
    mkdir "$OUT/.hang/$r" 2>/dev/null || continue
    if mot_run "$r" "$gpu"; then touch "$OUT/done/run_$r"; else ma=1; fi
  done
  return "$ma"
}

echo "===== $TEN | $(hostname) | smoke=$SMOKE | $(date '+%F %T') ====="
echo "cum: $(env | grep -E '^(PET_|RANK=|WORLD_SIZE=|MASTER_|NNODES=|NODE_RANK=|CUDA_VISIBLE_DEVICES=)' | sort | tr '\n' ' ')"
echo "o dia: $(df -h . | tail -1)"

# Mot may la du (toi da 2 GPU). Neu cum goi script tren ca 2 may thi chi may 0 chay.
so_may="${PET_NNODES:-${WORLD_SIZE:-1}}"; so_may="${so_may##*:}"
may="${PET_NODE_RANK:-${RANK:-0}}"
if [ "$so_may" -gt 1 ] 2>/dev/null && [ "$may" -gt 0 ] 2>/dev/null && [ "${CHAY_MAY_PHU:-0}" != 1 ]; then
  echo "May $may/$so_may: may 0 chay toan bo, may nay khong lam gi."
  exec 1>&3 2>&3; sleep 1; exit 0
fi
# cum dat san cac bien nay, de nguyen thi torchrun treo
for v in $(compgen -e | grep '^PET_' || true) MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK; do unset "$v"; done
DIST="--standalone --nproc_per_node $GPU_MOI_RUN"

trap ket_thuc EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

if command -v flock >/dev/null; then
  exec 9>"$OUT/.khoa"
  flock -n 9 || loi "job truoc cua $TEN van dang chay"
fi

con_lai=0
for r in $RUNS; do [ -f "$OUT/done/run_$r" ] || con_lai=$((con_lai + 1)); done
[ "$con_lai" -eq 0 ] && { echo "Moi run da xong, chi in lai bang."; exit 0; }

source "${VENV:-/mnt/local/uvenvs/$TEN}/bin/activate" || loi "chua co env $TEN, can chay #i $TEN.txt"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export WANDB_MODE=disabled WANDB_DISABLED=true
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TQDM_MININTERVAL=30
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_DISABLE=1
export HF_HOME="$PWD/.cache/huggingface"

for f in $CAN_CO; do [ -e "$f" ] || loi "thieu $f, xem download.txt"; done

[ "$GPU_TOI_DA" -le 2 ] && [ "$GPU_MOI_RUN" -le "$GPU_TOI_DA" ] || loi "GPU_TOI_DA phai la 1 hoac 2"
can=$(( con_lai * GPU_MOI_RUN ))
[ "$can" -gt "$GPU_TOI_DA" ] && can=$GPU_TOI_DA
GPUS="${GPUS-$GPU_CO_DINH}"
command -v nvidia-smi >/dev/null || loi "khong co nvidia-smi"
if [ -n "$GPUS" ]; then
  doi_gpu $GPUS || loi "het ${CHO_PHUT:-20} phut ma GPU chi dinh van khong du bo nho trong"
else
  chon_gpu "$can" || loi "het ${CHO_PHUT:-20} phut van khong du GPU trong"
fi
echo "DUNG GPU: $GPUS"

CUDA_VISIBLE_DEVICES="${GPUS// /,}" python - <<'PY' || loi "torch khong chay duoc tren GPU"
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "| so GPU", torch.cuda.device_count())
assert torch.cuda.device_count() > 0, "khong thay GPU"
for i in range(torch.cuda.device_count()):
    x = torch.randn(64, 64, device="cuda:%d" % i)
    assert torch.isfinite(x @ x).all()
    print(i, torch.cuda.get_device_name(i), "ok")
PY

# Chay thu moi loai voi 2 bai ti hon, vai phut. Loai nao hong thi bo cac run cua loai do, cac loai khac van chay.
g1=${GPUS%% *}
buoc chay_thu "$g1" python run.py --smoke --out "$OUT" || loi "chay thu hong het"
# con loai hong thi lan gui sau thu lai dung loai do
[ "$(ls "$OUT"/done/ok_* 2>/dev/null | wc -l)" -ge 9 ] || rm -f "$OUT/done/chay_thu"
[ "$SMOKE" = 1 ] && exit 0

# Moi GPU co RUN_MOI_GPU tho, bot di neu GPU con it bo nho trong (moi run can khoang 70 GB)
chay_hang() {
  local moi_gpu=$1 g i cho mem ma=0 p pids=""
  rm -rf "$OUT/.hang"; mkdir -p "$OUT/.hang"
  for g in $GPUS; do
    mem=$(bo_nho "$g")
    cho=$(( ${mem:-0} / 71000 )); [ "$cho" -lt 1 ] && cho=1
    [ "$cho" -gt "$moi_gpu" ] && cho=$moi_gpu
    echo "GPU $g: trong ${mem:-?} MiB, $cho run cung luc"
    for i in $(seq "$cho"); do tho "$g" & pids="$pids $!"; done
  done
  for p in $pids; do wait "$p" || ma=1; done
  return "$ma"
}
chay_hang "$RUN_MOI_GPU" && exit 0
echo "Co run hong, thu lai mot lan, moi GPU chi 1 run"
chay_hang 1
exit $?
