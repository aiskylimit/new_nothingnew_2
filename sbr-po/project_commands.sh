#!/usr/bin/env bash
# SBR-PO tren Bang 1 cua "Learning to Reason without External Rewards" (Qwen2.5-1.5B va 3B, train tren MATH). Offline hoan toan.
# Chay: bash ./project_commands.sh     Bi dung giua chung thi gui lai dung lenh nay: phan xong duoc bo qua, train tiep tu ban luu gan nhat.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# ===================== CAI DAT (sua o day) =====================
: "${GPU_15B=2,3}"            # 1.5B: GPU dau cho vLLM (sinh cau tra loi, cham diem), GPU sau de train. De trong "" = khong chay
: "${GPU_3B=4,5}"             # 3B: nhu tren. Hai model chay song song
: "${METHODS:=sbrpo sbrpo-sc}" # sbrpo: thuong = dap an dung (so voi GRPO) | sbrpo-sc: thuong = self-certainty (so voi INTUITOR)
: "${NUM_ITERATIONS:=2}"      # so lan cap nhat moi luot sinh. Bai bao: 1. De 1 thi ham h cua SBR-PO khong co tac dung
: "${GENERATOR:=lr}"          # ham h: lr | sba | kliep
: "${GAMMA:=2.0}"
: "${TAU:=0.1}"
: "${SEED:=7}"                # tu day xuong: dung nhu bai bao
: "${LR:=3e-6}"
: "${BETA:=0.005}"            # phat KL so voi model goc
: "${BENCHMARKS:=gsm8k math500 crux mmlu_pro}"
: "${SAVE_STEPS:=20}"         # so chan; ca lan train co 116 buoc
: "${VLLM_MEM:=0.5}"          # phan bo nho GPU cho vLLM
: "${MIN_FREE_MB:=110000}"    # GPU con trong it hon muc nay thi khong chay (tranh dung cho nguoi khac)
# ===============================================================

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
VENV="${SBR_VENV:-/mnt/local/uvenvs/sbr-po}"
BASE="${SBR_BASE:-/mnt/local/$PROJECT_NAME/sbr-po}"   # phai trung voi download.txt
OUT="$BASE/output"                                   # chi co 2 file: sbr-po.log va download.zip
RUNS="$BASE/runs"
mkdir -p "$OUT" "$RUNS" "$BASE/.cache"

if [ -z "${SBR_LOCKED:-}" ]; then
  exec 9> "$BASE/.lock"
  flock -n 9 || { echo "Job sbr-po truoc van dang chay. Xem log: #2 -f-$OUT/sbr-po.log +a"; exit 0; }
  # Chay tu mot ban sao, de git pull trong luc chay khong doi code giua chung
  rm -rf "$BASE/code" && cp -r . "$BASE/code" || exit 1
  export SBR_LOCKED=1 GPU_15B GPU_3B
  exec bash "$BASE/code/project_commands.sh"
fi

exec > >(trap '' TERM INT; exec tee -a "$OUT/sbr-po.log" 9>&-) 2>&1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "===== SBR-PO | 1.5B: GPU ${GPU_15B:-khong} | 3B: GPU ${GPU_3B:-khong} | $METHODS | NUM_ITERATIONS=$NUM_ITERATIONS $GENERATOR gamma=$GAMMA tau=$TAU ====="

PY="$VENV/bin/python"
[ -x "$PY" ] || { say "ERROR: chua co moi truong $VENV. Chay job '#i sbr-po.txt' truoc."; exit 1; }
unset PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
for v in $(compgen -e | grep '^PET_') MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK; do unset "$v"; done
export PATH="$VENV/bin:$PATH" PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export USER="${USER:-sbrpo}" LOGNAME="${LOGNAME:-${USER:-sbrpo}}"   # vLLM can ten nguoi dung
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export HF_HOME="$BASE/.cache/huggingface" VLLM_CACHE_ROOT="$BASE/.cache/vllm" XDG_CACHE_HOME="$BASE/.cache"
export WANDB_MODE=disabled HF_DATASETS_DISABLE_PROGRESS_BARS=1 VLLM_HOST_IP=127.0.0.1 VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

report() { "$PY" -m sbrpo.report --base "$BASE" "$@"; }   # bang ket qua + download.zip (luon duoi 20 MB)

# ---------- Cac tien trinh con: moi cai mot nhom rieng, de khi dung thi khong sot tien trinh nao giu GPU
CHILDREN=""
start() { setsid "$@" 9>&- & LAST=$!; CHILDREN="$CHILDREN $LAST"; }
stop() {
  local p=$1 i
  kill -TERM -- "-$p" 2>/dev/null
  for i in $(seq 20); do kill -0 -- "-$p" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$p" 2>/dev/null
  wait "$p" 2>/dev/null
  CHILDREN=" $CHILDREN "; CHILDREN="${CHILDREN/ $p / }"
}
stop_all() { local p; for p in $CHILDREN; do stop "$p"; done; }

free_port() {  # cong p dau tien tu $1 ma ca p va p+1 deu trong (may dung chung)
  "$PY" - "$1" <<'EOF'
import socket, sys
def free(p):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: s.bind(("", p)); return True
        except OSError: return False
print(next(p for p in range(int(sys.argv[1]), int(sys.argv[1]) + 100, 2) if free(p) and free(p + 1)))
EOF
}

evaluate() {  # ten, model, size, gpu, benchmark...
  local name=$1 model=$2 size=$3 gpu=$4 rc; shift 4
  say "Cham diem $name: $*"
  CUDA_VISIBLE_DEVICES="$gpu" start "$PY" -m sbrpo.evaluate --model "$model" --data "$BASE/data" --config "configs/math_$size.yaml" \
    --out "$RUNS/eval_$name.json" --gpu_memory_utilization "$VLLM_MEM" --benchmarks "$@" > "$RUNS/eval_$name.log" 2>&1
  wait "$LAST"; rc=$?; stop "$LAST"
  grep -E "^eval_$name " "$RUNS/eval_$name.log"
  [ "$rc" -eq 0 ] || { say "LOI cham diem $name:"; tail -n 40 "$RUNS/eval_$name.log"; }
  return "$rc"
}

train() {  # size, phuong phap, model, gpu vLLM, gpu train, cong
  local size=$1 method=$2 model=$3 vgpu=$4 tgpu=$5 port=$6 run="$RUNS/$1_$2" reward n server rc i
  [ -f "$run/done" ] && return 0
  mkdir -p "$run"
  case "$method" in sbrpo) reward=accuracy ;; sbrpo-sc) reward=self_certainty ;; *) say "ERROR: khong co phuong phap $method"; return 1 ;; esac
  n=$(awk -F, '{print NF}' <<< "$tgpu")
  [ $((224 % n)) -eq 0 ] || { say "ERROR: so GPU train phai la 1, 2, 4, 7 hoac 8"; return 1; }

  port=$(free_port "$port")
  CUDA_VISIBLE_DEVICES="$vgpu" start "$PY" -m sbrpo.vllm_server --model "$model" --port "$port" --gpu_memory_utilization "$VLLM_MEM" > "$run/vllm.log" 2>&1
  server=$LAST
  for i in $(seq 240); do
    grep -q "vLLM server is ready" "$run/vllm.log" && break
    kill -0 "$server" 2>/dev/null || break
    sleep 5
  done
  if ! grep -q "vLLM server is ready" "$run/vllm.log"; then
    say "LOI: vLLM khong len:"; tail -n 40 "$run/vllm.log"; stop "$server"; return 1
  fi
  say "Train $size $method (GPU $tgpu, vLLM GPU $vgpu)"
  CUDA_VISIBLE_DEVICES="$tgpu" start "$PY" -m accelerate.commands.launch --config_file configs/zero2.yaml --num_processes "$n" \
    --main_process_port $((port + 1)) --module sbrpo.train --config "configs/math_$size.yaml" \
    --model_name_or_path "$model" --train_file "$BASE/data/math/train-00000-of-00001.parquet" --output_dir "$run" \
    --gradient_accumulation_steps $((224 / n)) --vllm_server_port "$port" --save_steps "$SAVE_STEPS" \
    --seed "$SEED" --learning_rate "$LR" --beta "$BETA" --num_iterations "$NUM_ITERATIONS" \
    --sbr_reward "$reward" --sbr_generator "$GENERATOR" --sbr_gamma "$GAMMA" --sbr_tau "$TAU" ${EXTRA_TRAIN:-} \
    > >(tee -a "$run/train.log") 2>&1
  wait "$LAST"; rc=$?
  stop "$LAST"; stop "$server"
  if [ "$rc" -ne 0 ] || [ ! -f "$run/config.json" ]; then
    say "LOI train $size $method (ma $rc). Cuoi log vLLM:"; tail -n 15 "$run/vllm.log"; return 1
  fi
  rm -rf "$run"/checkpoint-*   # chi de chay tiep, 22-43 GB moi ban; model cuoi da luu
  touch "$run/done"
}

run_size() {  # size, "gpu vLLM,gpu train...", cong
  local size=$1 vgpu=${2%%,*} tgpu=${2#*,} port=$3 model="$BASE/models/Qwen2.5-$(tr b B <<< "$1")" g free method run settings try ok=0
  trap 'trap "" TERM INT; stop_all; exit 143' TERM INT
  [ "$vgpu" != "$tgpu" ] && [ -n "$tgpu" ] || { say "ERROR: can it nhat 2 GPU cho $size (mot cho vLLM, mot de train)"; return 1; }
  for g in "$model/config.json" "$BASE/models/paper_grpo_$size/config.json" "$BASE"/data/{math/train,gsm8k/test,crux/test,mmlu_pro/test}-00000-of-00001.parquet "$BASE/data/math500/test.jsonl"; do
    [ -s "$g" ] || { say "ERROR: thieu $g. Chay job '#d' voi sbr-po/download.txt truoc."; return 1; }
  done
  for g in ${2//,/ }; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [ "${free:-0}" -ge "$MIN_FREE_MB" ] || { say "ERROR: GPU $g chi con ${free:-0} MiB trong (can $MIN_FREE_MB). Cho GPU trong hoac doi GPU o dau project_commands.sh."; return 1; }
  done

  CUDA_VISIBLE_DEVICES="$2" "$PY" -m sbrpo.check || { say "ERROR: kiem tra GPU/thu vien khong dat"; return 1; }

  # 1. Checkpoint GRPO cua tac gia: diem phai gan Bang 1 thi moi duoc lay so cua bai lam baseline
  for try in 1 2; do evaluate "${size}_paper_grpo" "$BASE/models/paper_grpo_$size" "$size" "$vgpu" gsm8k math500 && break; done

  # 2. Train va cham tung phuong phap
  settings="iter=$NUM_ITERATIONS h=$GENERATOR gamma=$GAMMA tau=$TAU seed=$SEED lr=$LR beta=$BETA"
  for method in $METHODS; do
    run="$RUNS/${size}_$method"
    if [ -f "$run/settings.txt" ] && [ "$(cat "$run/settings.txt")" != "$settings" ]; then
      g="${size}_${method}_old$(date +%m%d%H%M)"
      say "Cai dat da doi, ket qua cu giu o $g: $(cat "$run/settings.txt")"
      rm -rf "$run"/checkpoint-*; mv "$run" "$RUNS/$g"
      for free in "$RUNS/eval_${size}_$method".*; do [ -e "$free" ] && mv "$free" "$RUNS/eval_$g.${free#"$RUNS/eval_${size}_$method".}"; done
    fi
    mkdir -p "$run"; echo "$settings" > "$run/settings.txt"
    for try in 1 2; do
      train "$size" "$method" "$model" "$vgpu" "$tgpu" "$port" && break
      grep -q "Collapse at step\|nan or inf" "$run/train.log" 2>/dev/null && { say "DUNG $size $method: model bi sap, chay lai cung vay. Xem dong loi o tren."; break; }
    done
    if [ -f "$run/done" ]; then
      for try in 1 2; do evaluate "${size}_$method" "$run" "$size" "$vgpu" $BENCHMARKS && break; done || ok=1
      [ -f "$RUNS/eval_${size}_$method.json" ] || ok=1
    else ok=1; fi
    report > /dev/null
  done
  return "$ok"
}

PIDS=""
on_exit() {
  local rc=$?
  trap '' TERM INT; trap - EXIT
  [ -n "$PIDS" ] && { kill -TERM $PIDS 2>/dev/null; wait $PIDS 2>/dev/null; }
  if [ "$rc" -eq 0 ]; then say "ALL DONE"; else say "CHUA XONG (ma $rc). Gui lai dung lenh cu de tiep tuc."; fi
  report
  echo "Tai ve: #2 -f-$OUT/sbr-po.log,$OUT/download.zip +a"
  sleep 1
}
trap on_exit EXIT
trap 'exit 143' TERM INT

nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
free_gb=$(df -Pk "$BASE" | awk 'NR==2{print int($4/1048576)}')
[ "$free_gb" -ge 170 ] || say "CANH BAO: o dia con $free_gb GB, can khoang 170 GB"

if [[ " $BENCHMARKS " == *" mmlu_pro "* ]] && ! find "$BASE/data/mmlu_pro_hf" -name 'validation*.parquet' 2>/dev/null | grep -q .; then
  say "CANH BAO: thieu $BASE/data/mmlu_pro_hf, tam bo qua MMLU-Pro. Tai xong (#d) thi gui lai job nay de cham bu."
  BENCHMARKS="${BENCHMARKS//mmlu_pro/}"
fi

SIZES=""
[ -n "$GPU_15B" ] && { run_size 1.5b "$GPU_15B" 18000 > >(trap '' TERM INT; exec sed -u 's/^/[1.5B] /' 9>&-) 2>&1 & SIZES="$SIZES $!"; }
[ -n "$GPU_3B" ] && { run_size 3b "$GPU_3B" 18100 > >(trap '' TERM INT; exec sed -u 's/^/[3B] /' 9>&-) 2>&1 & SIZES="$SIZES $!"; }
PIDS="$SIZES"
( while sleep "${REPORT_SEC:-1800}"; do report > /dev/null; done ) 9>&- & PIDS="$PIDS $!"   # cap nhat download.zip trong luc chay
rc=0
for p in $SIZES; do wait "$p" || rc=1; done
exit "$rc"
