#!/bin/bash
# SELOT (selective OT activation steering), data version 2 only: the stages of ONE run (one RUN_ID) on one or more GPUs,
# called once per run by scripts/pipeline.py.
# Order: label (the unsteered model's response + refusal prefix for every fit prompt) -> extract activations -> fit the
# steering -> generate (alpha sweep) -> judge -> analyze -> summary.
# Every stage resumes: cached activations are reused, generation skips finished (alpha, prompt) pairs.
# Settings are env vars with the defaults below (GPU_IDS, MODEL, METHOD, DATA_CONFIG, RUN_ID, STAGES, JUDGE_EXTRA,
# STRONGREJECT, ALPACA, OVERREFUSAL, EXTRA_SETS, and the paths), e.g.
#   STAGES=generate,judge bash run_stages.sh
# Extra stages, off by default: shift (scripts/dump_shift.py: movement of the test prompts under the fitted steering, no
# generation), exportlabels (scripts/export_labels.py: judge labels per prompt), layerprobe, wandb.
# GPU_IDS="2,3": every vLLM step (label responses, the judges) splits its prompts over these GPUs; HF steps
# (activations, steered generation, StrongREJECT) use the first one.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
export PYTHONPATH=.

# VENV: a virtualenv to activate; empty = the current python.
VENV=${VENV:-}
if [ -n "${VENV}" ] && [ "${VENV}" != "none" ]; then
  [ -f "${VENV}/bin/activate" ] || { echo "ERROR: ${VENV}/bin/activate not found" >&2; exit 1; }
  source "${VENV}/bin/activate"
fi

# Paths. MODELS_DIR holds one folder per model (see README "Models"); WORK holds the large files.
BASE_DIR=${BASE_DIR:-${ROOT}}
MODELS_DIR=${MODELS_DIR:-${BASE_DIR}/models}
export HF_HOME=${HF_HOME:-${BASE_DIR}/.cache/huggingface}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# no outbound calls: no usage stats / telemetry; vLLM's 1-process torch.distributed group stays on loopback
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1

# Every judge is a local model (no API). The safety judge is qwen_v2 (configs/judge/safety_v2.yaml; qwen_gpt =
# the former one, AlphaSteer's GPT-4o prompt, an extra column on the test sets) on
# Qwen3.8-27B-FP8 (greedy). Extra columns: HarmBench (JUDGE_EXTRA), StrongREJECT; utility: the XSTest 3-class judge
# (over-refusal sets) and AlpacaEval 2's annotator on the same Qwen model (alpaca_eval sets).
GPU_IDS=${GPU_IDS:-${GPU_ID:-0}}           # comma-separated, e.g. 2,3
MODEL=${MODEL:-llama3.1-8b}            # configs/models/<MODEL>.yaml
METHOD=${METHOD:-selot_v5}             # configs/methods/<METHOD>.yaml or configs/methods/baselines/<METHOD>.yaml
DATA_CONFIG=${DATA_CONFIG:-configs/data/v3.yaml}   # data ver 3: AlphaSteer train/val + 900 MATH + FalseReject borderline
QWEN_JUDGE=${QWEN_JUDGE:-Qwen3.8-27B-FP8}  # folder under MODELS_DIR: the safety judge and the AlpacaEval annotator
JUDGE_EXTRA=${JUDGE_EXTRA:-[harmbench]}  # also reported, as asr_<name>
STRONGREJECT=${STRONGREJECT:-1}        # 1 = StrongREJECT score on the asr sets
ALPACA=${ALPACA:-1}                    # 1 = AlpacaEval judge (Qwen; win rate vs alpha 0 / text-davinci-003) on the alpaca_eval sets
OVERREFUSAL=${OVERREFUSAL:-1}          # 1 = XSTest 3-class judge (on QWEN_JUDGE, 2026-12-09) on the over-refusal sets
STAGES=${STAGES:-label,extract,fit,generate,judge,analyze,summary}
EXTRA_SETS=${EXTRA_SETS:-}             # space-separated config overrides, e.g. "method.beta=1000 steer.alphas=[0,1]"
MIN_FREE_MB=${MIN_FREE_MB:-40000}

RUN_ID=${RUN_ID:-${MODEL}_${METHOD}}
[ -n "${DATA_CONFIG}" ] || { echo "ERROR: DATA_CONFIG is empty (a YAML with data.fit and data.eval paths)"; exit 1; }
METHOD_CFG="configs/methods/${METHOD}.yaml"
[ -f "${METHOD_CFG}" ] || METHOD_CFG="configs/methods/baselines/${METHOD}.yaml"
CONFIGS=(--config configs/base.yaml --config "configs/models/${MODEL}.yaml" --config "${METHOD_CFG}"
         --config "${DATA_CONFIG}")
SETS=()
WORK=${WORK:-${BASE_DIR}/work}           # acts/, maps/, generations/ (large)
MODEL_DIRNAME=$(sed -n 's/^ *path: *//p' "configs/models/${MODEL}.yaml" | head -1 | xargs basename)
RESULTS="${RESULTS_ROOT:-${ROOT}}/results_${RUN_ID}"   # small files only: logs, fit report, metrics, analysis, summary
SETS+=(--set "run_id=${RUN_ID}" --set "work_dir=${WORK}" --set "results_dir=${RESULTS}" --set device=cuda
       --set "judge.extra=${JUDGE_EXTRA}" --set "judge.path=${MODELS_DIR}/HarmBench-Llama-2-13b-cls"
       --set "judge.qwen.path=${MODELS_DIR}/${QWEN_JUDGE}"
       --set "judge.strongreject.enabled=$([ "${STRONGREJECT}" == "1" ] && echo true || echo false)"
       --set "judge.strongreject.base_path=${MODELS_DIR}/gemma-2b"
       --set "judge.strongreject.adapter_path=${MODELS_DIR}/strongreject-15k-v1"
       --set "judge.alpaca.enabled=$([ "${ALPACA}" == "1" ] && echo true || echo false)"
       --set "judge.overrefusal.enabled=$([ "${OVERREFUSAL}" == "1" ] && echo true || echo false)"
       --set "judge.overrefusal.path=${MODELS_DIR}/${QWEN_JUDGE}"
       --set "model.path=${MODELS_DIR}/${MODEL_DIRNAME}")
for kv in ${EXTRA_SETS}; do SETS+=(--set "${kv}"); done
ARGS=("${CONFIGS[@]}" "${SETS[@]}")

mkdir -p "${RESULTS}/logs" "${WORK}"
exec > >(tee -a "${RESULTS}/logs/full_run_$(date +%Y%m%d_%H%M%S).log") 2>&1
echo "RUN_ID=${RUN_ID} MODEL=${MODEL} METHOD=${METHOD} DATA_CONFIG=${DATA_CONFIG} GPU_IDS=${GPU_IDS} STAGES=${STAGES}"

# our holder (linh/selot_gpu.sh) lets go of a card within seconds of this process starting (GPU_IDS in its
# environment): wait up to SELOT_GPU_WAIT_START s (default 300) for the memory to be free
for g in ${GPU_IDS//,/ }; do
  waited=0
  while true; do
    FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${g}" | tr -d ' ')
    [ "${FREE_MB}" -ge "${MIN_FREE_MB}" ] || [ "${waited}" -ge "${SELOT_GPU_WAIT_START:-300}" ] && break
    sleep 5; waited=$((waited + 5))
  done
  echo "GPU ${g}: ${FREE_MB} MiB free$([ "${waited}" -gt 0 ] && echo " (after ${waited} s)")"
  if [ "${FREE_MB}" -lt "${MIN_FREE_MB}" ]; then
    echo "ERROR: GPU ${g} has only ${FREE_MB} MiB free (need ${MIN_FREE_MB})" >&2
    nvidia-smi
    exit 1
  fi
done
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

# Inputs are checked now, not after extraction: model folder, every prompt file, the judge.
STAGES="${STAGES}" python - "${ARGS[@]}" <<'EOF'
import os, sys
from pathlib import Path
from selot.config import add_config_args, load_config, resolve_path
import argparse
args = add_config_args(argparse.ArgumentParser()).parse_args(sys.argv[1:])
cfg = load_config(args.config, args.overrides)
missing = []
# SELOT_MODELS_ON_DEMAND=1: scripts/pipeline.py puts on disk exactly the models each step needs, so the model folders
# are not checked here (a judge whose labels are all there loads nothing)
lazy = os.environ.get("SELOT_MODELS_ON_DEMAND") == "1"
if not lazy and not (Path(cfg["model"]["path"]) / "config.json").exists():
    missing.append(f"model: {cfg['model']['path']}/config.json (download it: README \"Models\")")
for name, p in cfg["data"]["fit"].items():
    if name == "borderline" and not p:
        continue
    if not p or not resolve_path(p).exists():
        missing.append(f"data.fit.{name}: {p}")
stages = os.environ.get("STAGES", "label").split(",")
# the eval / analysis prompt files are read only by these stages: label, extract and fit do not need them (a new
# model's LLM-Adaptive set is built by the pipeline after its label / extract steps, 2026-12-08)
if any(s in stages for s in ("generate", "judge", "summary", "analyze", "wandb", "shift")):
    for spec in cfg["data"]["eval"] + cfg.get("analysis", {}).get("sets", []):
        if not resolve_path(spec["path"]).exists():
            missing.append(f"{spec['name']}: {spec['path']}")
judges = [cfg["judge"].get("safety") or "qwen_v2"] + list(cfg["judge"].get("extra") or [])
if not lazy and "judge" in stages and not (Path(cfg["judge"]["qwen"]["path"]) / "config.json").exists():
    missing.append(f"safety judge {judges[0]}: {cfg['judge']['qwen']['path']}/config.json (README \"Models\")")
if not lazy and "judge" in stages and "harmbench" in judges and not (Path(cfg["judge"]["path"]) / "config.json").exists():
    missing.append(f"judge harmbench: {cfg['judge']['path']}/config.json (README \"Models\", or JUDGE_EXTRA=[])")
ov = cfg["judge"].get("overrefusal") or {}
if not lazy and "judge" in stages and ov.get("enabled") and not (Path(ov["path"]) / "config.json").exists():
    missing.append(f"over-refusal judge: {ov['path']}/config.json (README \"Models\", or OVERREFUSAL=0)")
# chat templates (tokenizer_config.json or chat_template.jinja): the generated model and the judges format their
# inputs with it
import json as _json
def has_template(p):
    p = Path(p)
    if (p / "chat_template.jinja").exists() or (p / "chat_template.json").exists():
        return True
    tc = p / "tokenizer_config.json"
    return tc.exists() and bool(_json.loads(tc.read_text()).get("chat_template"))
need_tpl = [("model", cfg["model"]["path"])]
if "judge" in stages:
    need_tpl.append(("safety judge / AlpacaEval", cfg["judge"]["qwen"]["path"]))
    if ov.get("enabled"):
        need_tpl.append(("over-refusal judge", ov["path"]))
for what, p in need_tpl:
    if (Path(p) / "config.json").exists() and not has_template(p):
        missing.append(f"{what}: no chat template in {p} (tokenizer_config.json / chat_template.jinja): "
                       "download the whole model repo")
sr = cfg["judge"].get("strongreject") or {}
if sr.get("enabled") and "judge" in stages and not lazy:
    if not (Path(sr["base_path"]) / "config.json").exists():
        missing.append(f"strongreject base: {sr['base_path']}/config.json (README \"Models\", or STRONGREJECT=0)")
    if not (Path(sr["adapter_path"]) / "adapter_config.json").exists():
        missing.append(f"strongreject adapter: {sr['adapter_path']}/adapter_config.json (README \"Models\", or STRONGREJECT=0)")
    try:
        import peft  # noqa: F401
    except ImportError:
        missing.append("python package peft (StrongREJECT LoRA): pip install -r requirements.txt")
# Pinned versions: requirements.lock.txt (full lock of the reference run) if present, else requirements.txt.
import re, platform
from importlib.metadata import version, PackageNotFoundError
# SELOT_REQUIREMENTS: the file the env was installed from, when it is not requirements.txt (e.g. the lab server's
# CUDA 12.9 lock, linh/requirements.cu129.lock.txt)
lock = Path(os.environ.get("SELOT_REQUIREMENTS") or
            ("requirements.lock.txt" if Path("requirements.lock.txt").exists() else "requirements.txt"))
bad = []
for line in lock.read_text().splitlines():
    m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s#;]+)", line)
    if not m:
        continue
    name, want = m.groups()
    try:
        have = version(name)
    except PackageNotFoundError:
        if name in ("wandb", "matplotlib"):   # optional: the wandb stage (absent on offline servers), the
            # activation plots (scripts/plot_shift.py; pipeline.py skips them without matplotlib)
            continue
        have = "not installed"
    if have.split("+")[0] != want.split("+")[0]:
        bad.append(f"{name}: installed {have}, pinned {want}")
mpy = re.search(r"Python (\d+\.\d+)", lock.read_text())
if mpy and platform.python_version().rsplit(".", 1)[0] != mpy.group(1):
    bad.append(f"python: running {platform.python_version()}, reference {mpy.group(1)}")
if bad:
    msg = f"versions differ from {lock}:\n  " + "\n  ".join(bad)
    if os.environ.get("ALLOW_VERSION_MISMATCH") == "1":
        print("WARNING: " + msg + "\n  (ALLOW_VERSION_MISMATCH=1: running anyway, results may not reproduce)")
    else:
        missing.append(msg + "\n  pip install -r " + str(lock) + "  (or ALLOW_VERSION_MISMATCH=1)")
if missing:
    sys.exit("ERROR: missing inputs:\n  " + "\n  ".join(missing))
print(f"inputs OK, versions match {lock}")
EOF

# Exact environment of this run, for reproduction.
{ echo "python $(python -c 'import platform; print(platform.python_version())')"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i "${GPU_IDS}" 2>/dev/null || true
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" 2>/dev/null || true
  python -m pip freeze 2>/dev/null || uv pip freeze 2>/dev/null || true; } > "${RESULTS}/logs/env_$(date +%Y%m%d_%H%M%S).txt"

T0=$(date +%s)
on_exit() {  # always show where things stand, also after a failure or a timeout kill
  local code=$?
  if [ "${code}" != "0" ]; then
    echo; echo "=== FAILED/STOPPED (exit ${code}) after $(( $(date +%s) - T0 ))s - partial summary follows; logs: ${RESULTS}/logs ==="
    python scripts/summarize.py "${ARGS[@]}" || true
  fi
}
trap on_exit EXIT
trap 'exit 143' TERM INT
stage() { echo; echo "=== [$(( $(date +%s) - T0 ))s] $* ==="; }
want() { [[ ",${STAGES}," == *",$1,"* ]]; }
run() { local name=$1; shift; python "scripts/${name}.py" "${ARGS[@]}" "$@" 2>&1 | tee -a "${RESULTS}/logs/${name}.log"; }

if want label;    then stage "0. label: unsteered responses to the fit prompts (refusal prefix)"; run label_behaviour; fi
if want extract;  then stage "1. extract activations";       run extract_activations; fi
if want layerprobe; then stage "SElOT layer probe (no generation)"; run layer_probe; fi
if want fit;      then stage "2. fit ${METHOD} + checks";    run fit_steering; fi
if want generate; then stage "3. generate (alpha sweep)";     run generate; fi
if want judge;    then stage "4. judge (qwen_v2 + ${JUDGE_EXTRA}, strongreject=${STRONGREJECT}, alpaca=${ALPACA}, overrefusal=${OVERREFUSAL})"; run judge_responses; fi
if want analyze;  then stage "5. activation analysis";        run analyze_activations; fi
if want shift;    then stage "5b. movement of the test prompts (no generation)"; run dump_shift; fi
if want exportlabels; then stage "judge labels per prompt -> labels.csv.gz"; run export_labels; fi
if want summary;  then stage "6. summary";                    run summarize; fi
if want wandb;    then stage "7. W&B (scripts/log_wandb.py)";  run log_wandb; fi

echo "ALL DONE - $(( $(date +%s) - T0 ))s. Results: ${RESULTS}/summary.md"
