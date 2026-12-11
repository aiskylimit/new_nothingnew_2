#!/usr/bin/env bash
# na26 gate-0 pilot: teacher sampling -> student SFT (2 families x 4 sources x 3 seeds) -> eval sampling -> metrics.
# Shares GPUs with other users: every GPU step first waits for enough free memory and never touches other processes.
set -uo pipefail
source /mnt/local/uvenvs/na26b/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_NO_DOWNLOAD=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1
cd "$(dirname "$0")"

BASE=/mnt/local/aiskylimit_new_nothingnew_2/na26
OUT=$BASE/out; LOG=$BASE/logs; CK=$BASE/ckpt
mkdir -p "$OUT/eval" "$OUT/teacher" "$OUT/metrics" "$LOG" "$CK"
IFS=, read -r G1 G2 <<< "${NA26_GPUS:-6,7}"
MINFREE=${NA26_MINFREE_MIB:-55000}
MEM=${NA26_VLLM_MEM:-0.25}
mp() { python -c "from common import model_path; print(model_path('$1'))"; }

echo "na26 start $(date -u +%FT%TZ) gpus=$G1,$G2 minfree=${MINFREE}MiB vllm_mem=$MEM"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
python -c "import importlib.metadata as m; print(chr(10).join(sorted(d.metadata['Name'] + '==' + d.version for d in m.distributions())))" > "$LOG/pip_freeze.txt" 2>&1
python -c "import sys, torch, vllm, transformers; print('env', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__, 'transformers', transformers.__version__)" || { echo "env broken"; exit 1; }
python -c "import importlib.metadata as m; print('pkgs', *[f'{p}={m.version(p)}' for p in ('kernels','protobuf','sentencepiece','tokenizers')])" 2>&1 | tail -1
miss=0
for d in Qwen3-8B Olmo-3-7B-Instruct granite-3.3-8b-instruct Qwen3-1.7B-Base SmolLM2-1.7B deberta-v3-large deberta-v3-large-generation-similarity Qwen3-Embedding-0.6B all-mpnet-base-v2; do
  [ -f "$BASE/models/$d/config.json" ] || [ -f "$BASE/models/$d/tokenizer_config.json" ] || { echo "missing model $d"; ls "$BASE/models/$d" 2>&1 | head -3; miss=1; }
done
for d in oasst2 novelty-bench infinite-chats-eval; do
  find "$BASE/data/$d" -name '*.parquet' 2>/dev/null | head -1 | grep -q . || { echo "missing data $d"; miss=1; }
done
[ $miss -eq 0 ] || { echo "preflight failed; stop"; exit 1; }

wait_mem() {  # $1 gpu
  local f i
  for i in $(seq 1 60); do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ')
    [ "${f:-0}" -ge "$MINFREE" ] && return 0
    echo "gpu$1 free ${f}MiB < ${MINFREE}MiB, waiting ($i/60)"; sleep 30
  done
  echo "gpu$1: not enough free memory after 30 min, stopping this lane"; return 1
}

step() {  # $1 gpu, $2 log name, rest = command; output to its own log, last lines to stdout
  local g=$1 name=$2; shift 2
  wait_mem "$g" || return 1
  CUDA_VISIBLE_DEVICES=$g "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[$(date -u +%H:%M:%S)] $name rc=$rc :: $(grep -E '^(gen|sft|metrics|prep):' "$LOG/$name.log" | tail -1)"
  [ $rc -ne 0 ] && { grep -E "Error|error:|ERROR|CUDA|out of memory|No such|not found|Exception" "$LOG/$name.log" | grep -vE "^\s*File " | tail -15; tail -3 "$LOG/$name.log"; }
  return $rc
}

teacher() {  # $1 key, $2 gpu
  local m; m=$(mp "$1")
  step "$2" "gen_sft_$1" python gen.py --model "$m" --prompts "$OUT/prompts/sft.jsonl" --out "$OUT/teacher/$1.sft.jsonl" \
       --mode chat --n 8 --temp 1.0 --top_p 0.95 --max_new 512 --seed 0 --mem "$MEM" || return 1
  step "$2" "gen_eval_T_$1" python gen.py --model "$m" --prompts "$OUT/prompts/eval.jsonl" --out "$OUT/eval/T_$1.jsonl" \
       --mode chat --n 8 --temp 1.0 --top_p 1.0 --max_new 256 --seed 0 --mem "$MEM"
}

base_eval() {  # $1 student key, $2 gpu
  step "$2" "gen_eval_B_$1" python gen.py --model "$(mp "$1")" --prompts "$OUT/prompts/eval.jsonl" --out "$OUT/eval/B_$1.jsonl" \
       --mode plain --n 8 --temp 1.0 --top_p 1.0 --max_new 256 --seed 0 --mem "$MEM"
}

student_lane() {  # $1 student key, $2 gpu
  local st=$1 g=$2 src sd name tg
  for sd in 0 1 2; do
    for src in human qwen3_8b olmo3_7b granite33_8b; do
      name="S_${st}__${src}__s${sd}"
      [ -f "$OUT/eval/$name.jsonl" ] && { echo "skip $name"; continue; }
      tg=""; [ "$src" != human ] && tg="$OUT/teacher/$src.sft.jsonl"
      step "$g" "sft_$name" python sft.py --student "$(mp "$st")" --prompts "$OUT/prompts/sft.jsonl" --source "$src" \
           --teacher_gen "$tg" --out "$CK/$name" --seed "$sd" || continue
      step "$g" "gen_eval_$name" python gen.py --model "$CK/$name" --prompts "$OUT/prompts/eval.jsonl" --out "$OUT/eval/$name.jsonl" \
           --mode plain --n 8 --temp 1.0 --top_p 1.0 --max_new 256 --seed "$sd" --mem "$MEM" \
        && rm -rf -- "${CK:?}/$name"
    done
  done
}

# 1) prompts
[ -f "$OUT/prompts/eval.jsonl" ] || python prep.py --n_sft 3000 --seed 0 > "$LOG/prep.log" 2>&1
tail -1 "$LOG/prep.log"
[ -f "$OUT/prompts/sft.jsonl" ] || { echo "prep failed"; tail -20 "$LOG/prep.log"; exit 1; }

# 2) teachers + base students (two GPUs in parallel)
( teacher qwen3_8b "$G1"; teacher granite33_8b "$G1" ) &
( teacher olmo3_7b "$G2"; base_eval qwen3_1p7b "$G2"; base_eval smollm2_1p7b "$G2" ) &
wait
for k in qwen3_8b olmo3_7b granite33_8b; do
  [ -f "$OUT/teacher/$k.sft.jsonl" ] || { echo "missing teacher samples $k; stop"; exit 1; }
done
python keep.py > "$LOG/keep.log" 2>&1; cat "$LOG/keep.log"

# 3) students: one family per GPU
student_lane qwen3_1p7b "$G1" &
student_lane smollm2_1p7b "$G2" &
wait

# 4) metrics + package for pulling
step "$G1" metrics python metrics.py --bs 512
mkdir -p "$BASE/pull"
tar -czf "$BASE/pull/na26_g0_eval.tar.gz" -C "$OUT" eval prompts/eval.jsonl
cp "$OUT/metrics/metrics.json" "$BASE/pull/" 2>/dev/null
ls -la "$BASE/pull"
python - <<'EOF'
import json
r = json.load(open("/mnt/local/aiskylimit_new_nothingnew_2/na26/out/metrics/metrics.json"))
for m, v in sorted(r["models"].items()):
    print(f"{m:40s} distinct {v['distinct']:.2f} d2 {v['distinct2']:.3f} " + " ".join(f"{k[:6]} {x:.3f}" for k, x in v["intra_emb"].items()))
for p in r["pairs"]:
    print(f"{p['head']:22s} <- {p['other']:40s} match {p['match']:.3f} rL {p['rougeL']:.3f} " + " ".join(f"{k[:6]} {x:.3f}" for k, x in p["emb"].items()))
print("null", r["null"])
EOF
echo "na26 done $(date -u +%FT%TZ)"
