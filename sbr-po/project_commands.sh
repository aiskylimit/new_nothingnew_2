#!/usr/bin/env bash
# SBR-PO tren Bang 1 cua "Learning to Reason without External Rewards" (Qwen2.5-1.5B va 3B, train tren MATH). Offline hoan toan.
# Chay: bash ./project_commands.sh     Bi dung giua chung thi gui lai dung lenh nay: phan xong duoc bo qua, train tiep tu ban luu gan nhat.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# ===================== CAI DAT (sua o day) =====================
: "${GPU_15B=2,3}"            # 1.5B: moi GPU deu co vLLM va train: cung sinh cau tra loi, cung train, cung cham diem. De trong "" = khong chay
: "${GPU_3B=4,5}"             # 3B: nhu tren. Hai model chay song song
: "${CONFIGS=4:0.1:2 4:0.3:2 4:0.1:1}"   # SBR-PO voi tung bo "so lan cap nhat moi luot sinh : tau : gamma", chay lan luot, xong bo nao cham diem bo do
: "${GENERATOR:=lr}"          # ham h: lr | sba | kliep
: "${REWARD:=accuracy}"       # accuracy = dap an dung | self_certainty
: "${KL_CAP:=5}"              # chan phat KL khi log(pi0/pi) cua mot token vuot muc nay (lan dau gradient vot len 3571). 0 = khong chan, nhu bai bao
: "${SEED:=7}"                # tu day xuong: dung nhu bai bao
: "${LR:=3e-6}"
: "${BETA:=0.005}"            # phat KL so voi model goc
: "${BENCHMARKS:=math_val gsm8k math500 crux mmlu_pro}"   # math_val: 4500 cau de chon tham so, khong thuoc Bang 1
: "${SAVE_STEPS:=40}"         # phai chia het cho so lan cap nhat; ca lan train co 58 x so lan cap nhat buoc
: "${VLLM_MEM:=0.3}"          # phan bo nho moi GPU cho vLLM, phan con lai de train
: "${ROWS:=32}"               # so cau moi GPU tinh cung luc khi train (4, 8, 16, 32): chi doi toc do, khong doi ket qua. Thieu bo nho thi tu giam mot nua
: "${MIN_FREE_MB:=110000}"    # moi GPU con trong tung nay la chay luon, du co nguoi khac hay job burning; chua du thi tu cho (1 phut xem lai mot lan)
# ===============================================================

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
VENV="${SBR_VENV:-/mnt/local/uvenvs/sbr-po}"
BASE="${SBR_BASE:-/mnt/local/$PROJECT_NAME/sbr-po}"   # phai trung voi download.txt
OUT="$BASE/output"                                   # sbr-po.log, download.zip (va download_extra_01.zip, ... neu nhieu): moi file duoi 20 MB
RUNS="$BASE/runs"
mkdir -p "$OUT" "$RUNS" "$BASE/.cache"

exec 9> "$BASE/.lock"
flock -n 9 || { echo "Job sbr-po truoc van dang chay. Xem log: #2 -f-$OUT/sbr-po.log +a"; exit 0; }
if [ "$(stat -c %s "$OUT/sbr-po.log" 2>/dev/null || echo 0)" -gt 5000000 ]; then mv "$OUT/sbr-po.log" "$BASE/sbr-po_$(date +%m%d%H%M).log"; fi   # log cu qua dai
exec > >(trap '' TERM INT; exec tee -a "$OUT/sbr-po.log" 9>&-) 2>&1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "===== SBR-PO | 1.5B: GPU ${GPU_15B:-khong} | 3B: GPU ${GPU_3B:-khong} | cap nhat:tau:gamma = $CONFIGS | h=$GENERATOR ====="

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

report() { "$PY" -m sbrpo.report --base "$BASE" "$@"; }   # bang ket qua, phan tich, cac file zip (moi file duoi 20 MB)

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

free_port() {  # cong p dau tien tu $1 ma p, p+1, ..., p+$2 deu trong (may dung chung)
  "$PY" - "$1" "$2" <<'EOF'
import socket, sys
def free(p):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: s.bind(("", p)); return True
        except OSError: return False
first, n = int(sys.argv[1]), int(sys.argv[2])
print(next(p for p in range(first, first + 90) if all(free(p + i) for i in range(n + 1))))
EOF
}

evaluate() {  # ten, model, size, "gpu,gpu...", benchmark... : moi GPU cham mot phan, cung luc
  local name=$1 model=$2 size=$3 gpus=(${4//,/ }) rc=0 b i=0 p part pids=""; shift 4
  say "Cham diem $name: $*"
  for p in "${!gpus[@]}"; do
    part=""; i=0
    for b in $(printf '%s\n' "$@" | grep -x mmlu_pro) $(printf '%s\n' "$@" | grep -vx mmlu_pro); do   # mmlu_pro dai nhat: rieng mot GPU
      if [ "${#gpus[@]}" -eq 1 ] || { [ "$b" = mmlu_pro ] && [ "$p" -eq 0 ]; } || { [ "$b" != mmlu_pro ] && [ "$p" -eq $((1 + i % (${#gpus[@]} - 1))) ]; }; then part="$part $b"; fi
      [ "$b" = mmlu_pro ] || i=$((i + 1))
    done
    [ -n "$part" ] || continue
    CUDA_VISIBLE_DEVICES="${gpus[$p]}" start "$PY" -m sbrpo.evaluate --model "$model" --data "$BASE/data" --config "configs/math_$size.yaml" \
      --out "$RUNS/eval_$name.json" --gpu_memory_utilization "$VLLM_MEM" --benchmarks $part > "$RUNS/eval_$name.gpu${gpus[$p]}.log" 2>&1
    pids="$pids $LAST:${gpus[$p]}"
  done
  for p in $pids; do
    wait "${p%:*}" || { rc=1; say "LOI cham diem $name:"; tail -n 40 "$RUNS/eval_$name.gpu${p#*:}.log"; }
    stop "${p%:*}"; grep -E "^eval_$name " "$RUNS/eval_$name.gpu${p#*:}.log"
  done
  return "$rc"
}

train() {  # size, ten run, model, "gpu,gpu...", cong, so cau tinh cung luc; dung ITER, TAU, GAMMA
  local size=$1 method=$2 model=$3 gpus=(${4//,/ }) port=$5 run="$RUNS/$1_$2" n servers="" rc i k p
  [ -f "$run/done" ] && return 0
  mkdir -p "$run"
  n=${#gpus[@]}
  [ $((896 % (n * $6))) -eq 0 ] || { say "ERROR: 896 cau khong chia het cho $n GPU x $6 cau"; return 1; }

  port=$(free_port "$port" "$n")   # n cong cho vLLM, cong cuoi cho train
  for k in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$k]}" start "$PY" -m sbrpo.vllm_server --model "$model" --port $((port + k)) --gpu_memory_utilization "$VLLM_MEM" > "$run/vllm$k.log" 2>&1
    servers="$servers $LAST"
  done
  k=0
  for p in $servers; do
    for i in $(seq 240); do
      grep -q "vLLM server is ready" "$run/vllm$k.log" && break
      kill -0 "$p" 2>/dev/null || break
      sleep 5
    done
    if ! grep -q "vLLM server is ready" "$run/vllm$k.log"; then
      say "LOI: vLLM khong len:"; tail -n 40 "$run/vllm$k.log"; for i in $servers; do stop "$i"; done; return 1
    fi
    k=$((k + 1))
  done
  say "Train $size $method (GPU $4: cung sinh cau tra loi, cung train)"
  CUDA_VISIBLE_DEVICES="$4" start "$PY" -m accelerate.commands.launch --config_file configs/zero1.yaml --num_processes "$n" \
    --main_process_port $((port + n)) --module sbrpo.train --config "configs/math_$size.yaml" \
    --model_name_or_path "$model" --train_file "$BASE/data/math/train-00000-of-00001.parquet" --output_dir "$run" \
    --per_device_train_batch_size "$6" --gradient_accumulation_steps $((896 / n / $6)) --vllm_server_port "$port" --save_steps "$SAVE_STEPS" \
    --seed "$SEED" --learning_rate "$LR" --beta "$BETA" --num_iterations "$ITER" \
    --sbr_kl_cap "$KL_CAP" --sbr_reward "$REWARD" --sbr_generator "$GENERATOR" --sbr_gamma "$GAMMA" --sbr_tau "$TAU" ${EXTRA_TRAIN:-} \
    > >(tee -a "$run/train.log") 2>&1
  wait "$LAST"; rc=$?
  stop "$LAST"; for i in $servers; do stop "$i"; done
  if [ "$rc" -ne 0 ] || [ ! -f "$run/config.json" ]; then
    say "LOI train $size $method (ma $rc). Cuoi log vLLM:"; tail -qn 15 "$run"/vllm?.log; return 1
  fi
  rm -rf "$run"/checkpoint-*   # chi de chay tiep, 22-43 GB moi ban; model cuoi da luu
  touch "$run/done"
}

wait_gpus() {  # "gpu,gpu...": cho toi khi du bo nho de chay, khong can GPU trong
  local g free short k=0
  while :; do
    short=""
    for g in ${1//,/ }; do
      free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      [ "${free:-0}" -ge "$MIN_FREE_MB" ] 2>/dev/null || short="$short GPU $g con ${free:-0} MiB."
    done
    [ -z "$short" ] && { [ "$k" -eq 0 ] || say "Du bo nho, bat dau chay"; return 0; }
    [ $((k % 30)) -eq 0 ] && say "CHO GPU: can $MIN_FREE_MB MiB moi GPU.$short Du la tu chay."
    k=$((k + 1)); sleep "${WAIT_SEC:-60}" & wait $!
  done
}

run_size() {  # size, "gpu,gpu...", cong
  local size=$1 port=$3 config ITER TAU GAMMA model="$BASE/models/Qwen2.5-$(tr b B <<< "$1")" g free method run settings try ok=0 rows=$ROWS from
  trap 'trap "" TERM INT; stop_all; exit 143' TERM INT
  for g in "$model/config.json" "$BASE"/data/{math/train,gsm8k/test,crux/test,mmlu_pro/test}-00000-of-00001.parquet "$BASE/data/math500/test.jsonl"; do
    [ -s "$g" ] || { say "ERROR: thieu $g. Chay job '#d' voi sbr-po/download.txt truoc."; return 1; }
  done
  wait_gpus "$2"
  CUDA_VISIBLE_DEVICES="$2" "$PY" -m sbrpo.check || { say "ERROR: kiem tra GPU/thu vien khong dat"; return 1; }

  # Model da train lan dau (cap nhat 2, tau 0.1, gamma 2): chi cham them bo con thieu, khong train lai
  if [ -f "$RUNS/${size}_sbrpo/done" ]; then
    evaluate "${size}_sbrpo" "$RUNS/${size}_sbrpo" "$size" "$2" $BENCHMARKS || ok=1
    report > /dev/null
  fi

  # Train va cham tung bo tham so
  for config in $CONFIGS; do
    IFS=: read -r ITER TAU GAMMA <<< "$config"
    { [ -n "$GAMMA" ] && [ $((SAVE_STEPS % ITER)) -eq 0 ]; } || { say "ERROR: bo tham so $config sai, hoac SAVE_STEPS=$SAVE_STEPS khong chia het cho $ITER"; ok=1; continue; }
    method="u${ITER}_tau${TAU}_g${GAMMA}"; [ "$GENERATOR" = lr ] || method="${method}_$GENERATOR"; [ "$REWARD" = accuracy ] || method="${method}_sc"
    settings="iter=$ITER h=$GENERATOR gamma=$GAMMA tau=$TAU seed=$SEED lr=$LR beta=$BETA klcap=$KL_CAP reward=$REWARD zero1 fp32delta gpus=$(wc -w <<< "${2//,/ }")"
    run="$RUNS/${size}_$method"
    if [ -f "$run/settings.txt" ] && [ "$(cat "$run/settings.txt")" != "$settings" ]; then
      g="${size}_${method}_old$(date +%m%d%H%M)"
      say "Cai dat da doi, ket qua cu giu o $g: $(cat "$run/settings.txt")"
      rm -rf "$run"/checkpoint-*; mv "$run" "$RUNS/$g"
      for free in "$RUNS/eval_${size}_$method".*; do [ -e "$free" ] && mv "$free" "$RUNS/eval_$g.${free#"$RUNS/eval_${size}_$method".}"; done
    fi
    mkdir -p "$run"; echo "$settings" > "$run/settings.txt"
    try=1
    while [ "$try" -le 2 ]; do
      [ -f "$run/done" ] || wait_gpus "$2"   # job khac co the vua chiem them bo nho
      from=$(cat "$run/train.log" 2>/dev/null | wc -l)
      train "$size" "$method" "$model" "$2" "$port" "$rows" && break
      if [ "$rows" -gt 4 ] && tail -n +$((from + 1)) "$run/train.log" 2>/dev/null | grep -qi "out of memory"; then
        rows=$((rows / 2)); say "Thieu bo nho: giam con $rows cau moi lan, chay tiep"; continue
      fi
      try=$((try + 1))
      grep -q "Collapse at step\|nan or inf" "$run/train.log" 2>/dev/null && { say "DUNG $size $method: model bi sap, chay lai cung vay. Xem dong loi o tren."; break; }
    done
    if [ -f "$run/done" ]; then
      for try in 1 2; do evaluate "${size}_$method" "$run" "$size" "$2" $BENCHMARKS && break; done || ok=1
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

if [[ " $BENCHMARKS " == *" math_val "* ]] && [ ! -s "$BASE/data/math_val/test-00000-of-00001.parquet" ]; then
  say "CANH BAO: thieu $BASE/data/math_val (tap de chon tham so), tam bo qua. Tai xong (#d) thi gui lai job nay de cham bu."
  BENCHMARKS="${BENCHMARKS//math_val/}"
fi

SIZES=""
[ -n "$GPU_15B" ] && { run_size 1.5b "$GPU_15B" 18000 > >(trap '' TERM INT; exec sed -u 's/^/[1.5B] /' 9>&-) 2>&1 & SIZES="$SIZES $!"; }
[ -n "$GPU_3B" ] && { run_size 3b "$GPU_3B" 18100 > >(trap '' TERM INT; exec sed -u 's/^/[3B] /' 9>&-) 2>&1 & SIZES="$SIZES $!"; }
PIDS="$SIZES"
( while sleep "${REPORT_SEC:-1800}"; do report; done ) > /dev/null 2>&1 9>&- & PIDS="$PIDS $!"   # cap nhat download.zip trong luc chay
# 15 phut mot lan: cong suat (W) trung binh va bo nho lon nhat cua cac GPU dang dung
( log="" k=0
  while sleep "${POWER_SEC:-10}" > /dev/null; do
    log="$log$(nvidia-smi -i "$(tr -s , <<< "$GPU_15B,$GPU_3B" | sed 's/^,//; s/,$//')" --query-gpu=index,power.draw,power.limit,memory.used,memory.total --format=csv,noheader,nounits)"$'\n'
    k=$((k + 1)); [ "$k" -ge "${POWER_N:-90}" ] || continue
    say "Cong suat$(awk -F', *' 'NF==5 {if (!n[$1]++) o[++c]=$1; w[$1]+=$2; l[$1]=$3; if ($4>m[$1]) m[$1]=$4; t[$1]=$5} END {for (i=1;i<=c;i++) {g=o[i]; printf " | GPU %s: %.0f/%.0f W, bo nho %.0f/%.0f GB", g, w[g]/n[g], l[g], m[g]/1024, t[g]/1024}}' <<< "$log")"
    log=""; k=0
  done ) 9>&- & PIDS="$PIDS $!"
rc=0
for p in $SIZES; do wait "$p" || rc=1; done
exit "$rc"
