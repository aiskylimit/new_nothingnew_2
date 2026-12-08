#!/usr/bin/env bash
# BORD GPT-2 XL (1.5B) -> GPT-2 Base (0.1B) (WASD Table 3 / Protocol B) offline job entrypoint.
# Mirrors OS_VDKL/project_commands.sh structure; by default runs FULL main BORD + ALL ablations
# (including Full-Vocab A3 and Reviewer-2 B1/B2), evaluating ALL experts, merges, and finals.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
# Reuse already-downloaded OS-VDKL models/datasets; keep BORD checkpoints separated under BASE_DIR
ASSETS_DIR="${BORD_ASSETS_DIR:-${OS_VDKL_BASE:-/mnt/local/${PROJECT_NAME}/os_vdkl}}"
BASE_DIR="${BORD_BASE:-${BASE_DIR:-/mnt/local/${PROJECT_NAME}/bord}}"
VENV="${BORD_VENV:-${OS_VDKL_VENV:-${ENV_DIR:-/mnt/local/uvenvs/os-vdkl}}}"
RESULTS_ROOT="${BORD_RESULTS_ROOT:-${ROOT}/results}"

GPU_IDS="${BORD_GPU_IDS:-${OS_VDKL_GPU_IDS:-6,7}}"
MIN_FREE_MB="${BORD_MIN_FREE_MB:-${OS_VDKL_MIN_FREE_MB:-20000}}"
RUN_ABLATIONS="${RUN_ABLATIONS:-1}"
EVAL_ALL_CANDIDATES="${EVAL_ALL_CANDIDATES:-1}"
EVAL_ALL_SUMS="${EVAL_ALL_SUMS:-0}"

if [ "${VENV}" != "none" ]; then
    if [ ! -f "${VENV}/bin/activate" ]; then
        echo "ERROR: ${VENV} does not exist. Run the env job first: header '#i os-vdkl.txt' in commands.sh" >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export OS_VDKL_NO_PUSH=1
export WANDB_DISABLED=True
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export HF_HOME="${HF_HOME:-${ASSETS_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
GPUS=$(( $(tr -cd ',' <<< "${GPU_IDS}" | wc -c) + 1 ))
export PROJECT_NAME ASSETS_DIR BASE_DIR RESULTS_ROOT GPUS EVAL_ALL_CANDIDATES EVAL_ALL_SUMS

mkdir -p "${RESULTS_ROOT}/logs" "${BASE_DIR}" "${TMPDIR}"
JOB_LOG="${RESULTS_ROOT}/logs/job_bord_gpt2_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${JOB_LOG}") 2>&1

echo "=== BORD GPT-2 FULL job start: $(date '+%F %T') ==="
echo "ROOT=${ROOT} | ASSETS_DIR=${ASSETS_DIR} | BASE_DIR=${BASE_DIR} | RESULTS_ROOT=${RESULTS_ROOT}"
echo "GPU_IDS=${GPU_IDS} (GPUS=${GPUS}) | RUN_ABLATIONS=${RUN_ABLATIONS} | EVAL_ALL_CANDIDATES=${EVAL_ALL_CANDIDATES}"
echo "VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"

if command -v nvidia-smi >/dev/null 2>&1 && [ "${MIN_FREE_MB}" -gt 0 ]; then
    for g in ${GPU_IDS//,/ }; do
        FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${g}" | tr -d ' ')
        echo "GPU ${g}: ${FREE_MB} MiB free"
        if [ "${FREE_MB}" -lt "${MIN_FREE_MB}" ]; then
            echo "ERROR: GPU ${g} has only ${FREE_MB} MiB free (need >= ${MIN_FREE_MB} MiB)" >&2
            nvidia-smi
            exit 1
        fi
    done
fi

python -c '
import torch, transformers
print(f"env: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
if torch.cuda.is_available():
    _ = torch.empty(1, device="cuda").normal_()
    print(f"cuda kernel ok: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
'

# ============================================================================
# 1. MAIN BORD RUN (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, Protocol B, WASD Table 3)
#    Default: Top-64 + exact logsumexp rest bucket, K=3, r=16, gamma=0.5, mu=0.02,
#    Subspace Sum lam* init, Phase-2 Group-Mixture Q_bar_P1 anchor.
# ============================================================================
echo; echo ">>> [1/11] MAIN BORD (Protocol B, Top-64 + exact rest, Bi-Ortho, Q_bar_P1)"
RUN_NAME="bord_main_k3_r16_top64rest_g0p5_mu0p02" \
    bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

if [ "${RUN_ABLATIONS}" = "1" ]; then
    # ------------------------------------------------------------------------
    # 2-3. Ablation A3: Full-Vocab vs Top-64 + rest (check if M=64 can be dropped)
    # ------------------------------------------------------------------------
    echo; echo ">>> [2/11] ABLATION A3a: Full-Vocab RKL + Full-Vocab JSD"
    VOCAB_MODE=full_vocab JSD_SCOPE=full \
        RUN_NAME="bord_abl_A3a_fullvocab_jsdfull" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    echo; echo ">>> [3/11] ABLATION A3b: Full-Vocab RKL + Top-64 JSD"
    VOCAB_MODE=full_vocab JSD_SCOPE=top64 \
        RUN_NAME="bord_abl_A3b_fullvocab_jsdtop64" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 4. Ablation A2: Top-64 only (NO rest bucket -> verifies tail leakage risk)
    # ------------------------------------------------------------------------
    echo; echo ">>> [4/11] ABLATION A2: Top-64 only (no rest bucket)"
    VOCAB_MODE=top64_only \
        RUN_NAME="bord_abl_A2_top64_only_norest" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 5. Ablation A1: Single-LoRA matched total rank (K=1, r=48 = K*r)
    # ------------------------------------------------------------------------
    echo; echo ">>> [5/11] ABLATION A1: Single-LoRA matched rank (K=1, r=48)"
    K=1 RANK=48 ALPHA=96 GAMMA_MAX=0.0 MU_ORTHO=0.0 ORTHO_MODE=none \
        SUM_LAMBDAS="1.0" INCLUDE_TIES=0 P2_INIT=sum P2_ANCHOR=group_mix \
        RUN_NAME="bord_abl_A1_single_lora_r48" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 6-7. Ablation A4: Gamma sweep (gamma=0.0 no splitting; gamma=1.0 tail-exile check)
    # ------------------------------------------------------------------------
    echo; echo ">>> [6/11] ABLATION A4a: gamma_max=0.0 (no JSD repulsion)"
    GAMMA_MAX=0.0 \
        RUN_NAME="bord_abl_A4a_gamma0p0" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    echo; echo ">>> [7/11] ABLATION A4b: gamma_max=1.0 (Theorem 4.3 boundary check)"
    GAMMA_MAX=1.0 \
        RUN_NAME="bord_abl_A4b_gamma1p0" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 8. Ablation A5: B-only ortho (like old OS-VDKL) vs Bi-ortho (A+B)
    # ------------------------------------------------------------------------
    echo; echo ">>> [8/11] ABLATION A5: B-only orthogonality (no A-ortho)"
    ORTHO_MODE=b_only \
        RUN_NAME="bord_abl_A5_b_only_ortho" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 9. Ablation A6: TIES Merge init vs BORD Subspace Sum init
    # ------------------------------------------------------------------------
    echo; echo ">>> [9/11] ABLATION A6: TIES merge init for Phase 2"
    P2_INIT=ties \
        RUN_NAME="bord_abl_A6_ties_init" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 10. Ablation A7: Phase-2 single best expert p_E anchor vs Group Mixture Q_bar_P1
    # ------------------------------------------------------------------------
    echo; echo ">>> [10/11] ABLATION A7: Phase-2 single expert p_E anchor"
    P2_ANCHOR=single_expert \
        RUN_NAME="bord_abl_A7_p2_single_expert" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 11a-b. Reviewer-2 Ablations B1 & B2 (vs direct raw Teacher RKL)
    # ------------------------------------------------------------------------
    echo; echo ">>> [11a/11] ABLATION B1: Direct 1-Phase FKL(p_T||q_S) + beta*RKL(q_S||p_T)"
    SKIP_PHASE1=1 P2_ANCHOR=teacher \
        RUN_NAME="bord_abl_B1_direct_1phase_teacher" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    echo; echo ">>> [11b/11] ABLATION B2: Phase-1 Subspace Sum Init + Phase-2 RKL(q_S||p_T)"
    P2_ANCHOR=teacher \
        RUN_NAME="bord_abl_B2_p2_anchor_teacher" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b
fi

# Print master summary across all completed GPT-2 runs
python - "${RESULTS_ROOT}" <<'PY'
import glob, json, os, sys
root = sys.argv[1]
paths = sorted(glob.glob(os.path.join(root, "*", "analysis_metrics.json")))
if paths:
    print("\n================ BORD GPT-2 MASTER SUMMARY ================")
    print(f"{'Run':<44} | {'Base':>6} | {'ExpMean':>7} | {'Merge':>6} | {'Final':>6} | {'Verdicts'}")
    print("-" * 105)
    for p in paths:
        tag = os.path.basename(os.path.dirname(p))
        d = json.load(open(p, encoding="utf-8"))
        runs = {r["role"]: r["avg"] for r in d.get("runs", [])}
        g = d.get("gain_breakdown", {})
        vs = ",".join(f"{v['status']}" for v in d.get("theorem_verdicts", []))
        base = f"{runs.get('base', float('nan')):.2f}" if "base" in runs else "-"
        emean = f"{g['experts_mean_avg_rougeL']:.2f}" if "experts_mean_avg_rougeL" in g else "-"
        mval = runs.get("merged_sum_best", runs.get("merged_ties"))
        mstr = f"{mval:.2f}" if mval is not None else "-"
        fstr = f"{runs.get('final', float('nan')):.2f}" if "final" in runs else "-"
        print(f"{tag:<44} | {base:>6} | {emean:>7} | {mstr:>6} | {fstr:>6} | {vs}")
PY
echo "=== BORD GPT-2 FULL job finished: $(date '+%F %T') ==="
