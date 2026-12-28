#! /bin/bash
# Llama on the Vietnamese data, then the missing single-task and ablation runs of Ours on Qwen. 25 jobs, ~83 GPU hours,
# ~22 h on GPUs 2-5 (a guess from earlier runs; GPUS="..." picks others). Every queue keeps this order:
# 1) Llama teachers: llama_vn_teacher_{bkee,vlsp2021,vlsp2020}, one Meta-Llama-3-8B-Instruct LoRA per dataset, 5 epochs
# 2) Ours, single-task, Qwen3-0.6B: general_single_ours_{maven,ace,geneva}_trust_lr3e-4, the datasets run36 left out, at
#    its first setting: csd, KD 0.9, span loss 2.0, soft gate, lr 3e-4, all train rows, 5 epochs. Needs no Llama teacher
# 3) Llama-3.2-1B-Instruct students, the setting of run38 (bio): 2000 rows per dataset (the rows of the Qwen runs),
#    10 epochs, LoRA r8, lr 3e-4, constant KD 0.9, seed 42: llama_vn_sel_random_shuf_e10_...
#      sft_lr3e-4   srkl_lr3e-4 (DistiLLM)   csd_lr3e-4   amid_lr3e-4
#      eventkd_csd_trust_lr3e-4      Ours: CSD + soft gate + span loss 1.0 on layers 14 16 <-> 29 32
# 4) the ablations of the EventKD paper for Ours, Qwen on bio at the setting of its best run (68.64): csd, KD 0.9, span
#    loss 1.0, Bernoulli gate, lr 2e-4, 2000 rows per dataset, 10 epochs: bio_sel_random_shuf_e10_eventkd_csd_trustb...
#    Only what no log has yet; <- marks the runs that exist (mean F1 of the last epoch):
#      token loss x span loss   nothing to run, complete without the gate: rkl 67.49 / eventkd_rkl 67.95,
#                               sfkl 65.71 / eventkd 65.49, csd 68.03 / eventkd_csd 68.08
#      all token pairs          _spanall: every pair of tokens of the row, equal weight (SPAN_LOCATE=all), vs 68.64
#      span weight              0 <- 67.22, 0.5 <- 68.43, 1 <- 68.64, 2 <- 68.05;  _span3 is missing
#      layers, teacher -> student (7 rows)
#        none                   <- ours_csd_kd0.9_trustb 67.22
#        33 36 -> 25 28         <- eventkd_csd_trustb 68.64
#        _L1       36 -> 28     (Llast exists only without the gate)
#        _L2wide   27 36 -> 19 28
#        _L3wide   28 32 36 -> 20 24 28
#        _L3       30 33 36 -> 22 25 28
#        _L4       27 30 33 36 -> 19 22 25 28
# 5) sensitivity of Ours on Llama, one thing changed at a time (its run in 3 is the middle point of both):
#      span weight (Ours is 1.0)     csd_trust_lr3e-4 (= 0)   eventkd_csd_trust_lr3e-4_span{0.5,2,4}
#      layers <student> <-> <teacher>, at the relative depth of run24's Qwen layers where it has them:
#        eventkd_csd_trust_lr3e-4_Llast   16 <-> 32               last layer only
#        eventkd_csd_trust_lr3e-4_Lmid    8 12 <-> 16 24          middle layers
#        eventkd_csd_trust_lr3e-4_L3      12 14 16 <-> 24 29 32   one more layer below Ours
# The span weight is not the KD ratio: loss = (1 - KD_RATIO) CE + KD_RATIO (KD + W_SPAN * span), before the gate.
# The Llama KD students wait until the three Llama teachers are done; nothing else does. Each GPU first waits for its
# run36 to run39 queues to end.
# Needs models/Meta-Llama-3-8B-Instruct and models/Llama-3.2-1B-Instruct (download.txt, gated on HF).
# A job whose console log already holds a finished run (WorkerState.SUCCEEDED) is skipped; FORCE=1 runs it again.
# A teacher is skipped only if its weights are still in results/llama3/vietnamese too; deleted ones are trained again.
# results: grep 'RESULT test' log2/<job>.log   (last epoch: 9, single-task 4; teachers: the one of the last 'BEST dev' line)
# SMOKE=1 bash run40.sh: every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows,
# into results_smoke/ and log2/smoke_*.log on port +1 (never skipped, no wait for the other runs).
cd "$(dirname "$0")"
mkdir -p log2

# every run needs the unified-ie venv (peft etc.); the image's own python3.10 has no peft
VENV=/mnt/local/uvenvs/unified-ie
if [ ! -f "${VENV}/bin/activate" ]; then
    echo "ERROR: ${VENV} does not exist: run install.sh" >&2
    exit 1
fi
source "${VENV}/bin/activate"

# the pod's PET_* rendezvous variables would override --master_port (see run.sh)
for v in $(compgen -e | grep '^PET_' || true); do unset "${v}"; done

# data: vietnamese.zip (download.txt) holds data/vietnamese/label_map.tsv and processed_data/vietnamese
if [ ! -f data/vietnamese/label_map.tsv ] || [ ! -f processed_data/vietnamese/all/qwen/train_0.bin ]; then
    [ -f vietnamese.zip ] || { echo "missing vietnamese.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking vietnamese.zip"
    python -c "import zipfile; zipfile.ZipFile('vietnamese.zip').extractall('.')" || exit 1
fi
for m in Meta-Llama-3-8B-Instruct Llama-3.2-1B-Instruct; do
    [ -f models/${m}/config.json ] || { echo "missing models/${m}: fetch it with download.txt first"; exit 1; }
done
# the vn rows in Llama's chat format, same rows and order as the Qwen folders (CPU, under a minute)
LLAMA_DIRS=()
for d in ner re ee all; do
    [ -f processed_data/vietnamese/${d}/llama/train.jsonl ] || LLAMA_DIRS+=(processed_data/vietnamese/${d})
done
if [ ${#LLAMA_DIRS[@]} -gt 0 ]; then
    PYTHONPATH=. python tools/qwen_to_llama.py --tokenizer models/Llama-3.2-1B-Instruct "${LLAMA_DIRS[@]}" || exit 1
fi
VN_SEL=selections/vietnamese/n2000/random.json
[ -f ${VN_SEL} ] || python tools/build_selection.py --domain vietnamese --data all --n 2000 --random-only || exit 1

# the Qwen jobs: data: specific_domain.zip holds data/specific_domain/label_map.tsv and processed_data/specific_domain
if [ ! -f data/specific_domain/label_map.tsv ] || [ ! -f processed_data/specific_domain/all/qwen/train_0.bin ]; then
    [ -f specific_domain.zip ] || { echo "missing specific_domain.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking specific_domain.zip"
    python -c "import zipfile; zipfile.ZipFile('specific_domain.zip').extractall('.')" || exit 1
fi
# processed_data.zip holds the general_domain label maps (a fresh server has none)
if [ ! -f data/general_domain/ee_label_map.tsv ] || [ ! -f data/general_domain/ner_label_map.tsv ]; then
    [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with download.txt first"; exit 1; }
    echo "unpacking processed_data.zip"
    python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
fi
[ -f processed_data/general_domain/mt_v2/qwen/train_0.bin ] || python tools/unpack_data.py mt_v2 || exit 1
[ -f processed_data/general_domain/ee_v2/qwen/train_0.bin ] || { echo "missing processed_data/general_domain/ee_v2: unpack processed_data.zip"; exit 1; }
for f in data/general_domain/ee_label_map.tsv data/general_domain/ner_label_map.tsv; do
    [ -f ${f} ] || { echo "missing ${f}"; exit 1; }
done

# the bio rows of the earlier runs
BIO_SEL=selections/specific_domain/n2000/random.json
[ -f ${BIO_SEL} ] || python tools/build_selection.py --domain specific_domain --n 2000 || exit 1

teacher_home () { echo $1/teachers/h200_qwen3-4b; }
for t in specific_domain/sft_4B_ner_bc5cdr specific_domain/sft_4B_re_ddi specific_domain/sft_4B_ee_phee \
         general_domain/sft_4B_ee_v2_ace general_domain/sft_4B_ee_v2_geneva general_domain/sft_4B_ee_v2_maven; do
    python tools/best_lora.py $(teacher_home ${t%%/*})/${t#*/} > /dev/null || { echo "missing teacher ${t}: fetch download.txt"; exit 1; }
done

PREFIX="" PORT_OFFSET=0 RESULTS=results
if [ "${SMOKE:-0}" = 1 ]; then
    # a torchrun wrapper appends the smoke flags (argparse keeps the last value) and moves only the --save
    # dir to results_smoke/
    PREFIX="smoke_" PORT_OFFSET=1 RESULTS=results_smoke
    mkdir -p log2/smoke_bin
    cat > log2/smoke_bin/torchrun <<EOF
#!/bin/bash
args=() prev=""
for a in "\$@"; do
    [ "\${prev}" = "--save" ] && a="\${a/results\//results_smoke/}"
    args+=("\${a}") prev="\${a}"
done
exec $(command -v torchrun) "\${args[@]}" --train-num 64 --dev-num 16 --epochs 1
EOF
    chmod +x log2/smoke_bin/torchrun
    export PATH="${PWD}/log2/smoke_bin:${PATH}"
fi

# every job as <log name> "<env and command>", put on the GPU with the least estimated minutes so far
GPU_LIST=(${GPUS:-2 3 4 5})
declare -A JOBS LOAD
for g in "${GPU_LIST[@]}"; do LOAD[$g]=0; done
add () {  # add <minutes> <log name> <env and command>
    local g best=${GPU_LIST[0]}
    for g in "${GPU_LIST[@]}"; do [ ${LOAD[$g]} -lt ${LOAD[$best]} ] && best=$g; done
    JOBS[$best]+="$2|$3;"
    LOAD[$best]=$((LOAD[$best] + $1))
}
TEACHER="FAMILY=llama bash scripts/domains/sft_teacher_4B.sh vietnamese"
STUDENT="FAMILY=llama STUDENT_LORA=8 STUDENT_LR=0.0003 EPOCHS=10 CURRICULUM=0 TRAIN_ROWS=${VN_SEL}"
KD="${STUDENT} KD_SCHEDULE=constant KD_RATIO=0.9 DOMAIN=vietnamese TEACHER_HOME=${RESULTS}/llama3/vietnamese"
BAM="bash scripts/general_domain/bam_0.6B_4B.sh all"
# 1) teachers first on every GPU, so a student waiting for them never blocks one
TEACHER_LOGS=()
add 100 llama_vn_teacher_bkee "${TEACHER} ee bkee"
add 90 llama_vn_teacher_vlsp2021 "${TEACHER} ner vlsp2021"
add 50 llama_vn_teacher_vlsp2020 "${TEACHER} re vlsp2020"
for d in bkee vlsp2021 vlsp2020; do TEACHER_LOGS+=(log2/${PREFIX}llama_vn_teacher_${d}.log); done
SEL=llama_vn_sel_random_shuf_e10
OURS="${KD} KD_TYPE=csd KD_TOKEN_WEIGHT=trust"
# 2) Ours, single-task (Qwen)
QBAM="bash scripts/general_domain/bam_0.6B_4B.sh"
declare -A DENV=([bio]="DOMAIN=specific_domain TEACHER_HOME=$(teacher_home specific_domain)"
                [general]="DOMAIN=general_domain TEACHER_HOME=$(teacher_home general_domain)")
BASE="STUDENT_LORA=8 KD_SCHEDULE=constant KD_TYPE=csd KD_RATIO=0.9"
# no EPOCHS: the script's default 5
SINGLE="${BASE} KD_TOKEN_WEIGHT=trust W_SPAN=2.0 STUDENT_LR=0.0003 ${DENV[general]}"
add 160 general_single_ours_maven_trust_lr3e-4 "${SINGLE} DATASET=maven ${QBAM} mt_v2"
add 30 general_single_ours_ace_trust_lr3e-4 "${SINGLE} DATASET=ace ${QBAM} mt_v2"
add 30 general_single_ours_geneva_trust_lr3e-4 "${SINGLE} DATASET=geneva ${QBAM} mt_v2"
# 3) the methods (Llama)
add 170 ${SEL}_sft_lr3e-4 "${STUDENT} bash scripts/domains/sft_student_0.6B.sh vietnamese"
add 250 ${SEL}_eventkd_csd_trust_lr3e-4 "${OURS} W_SPAN=1.0 ${BAM}"
add 240 ${SEL}_csd_lr3e-4 "${KD} KD_TYPE=csd W_SPAN=0 ${BAM}"
add 240 ${SEL}_srkl_lr3e-4 "${KD} KD_TYPE=srkl W_SPAN=0 ${BAM}"
add 250 ${SEL}_amid_lr3e-4 "${KD} KD_TYPE=amid W_SPAN=0 ${BAM}"
# 4) ablations (Qwen, bio)
BIO="${BASE} KD_TOKEN_WEIGHT=trust_bern STUDENT_LR=0.0002 EPOCHS=10 CURRICULUM=0 TRAIN_ROWS=${BIO_SEL} ${DENV[bio]}"
NAME=bio_sel_random_shuf_e10_eventkd_csd_trustb
add 215 ${NAME}_spanall "${BIO} W_SPAN=1.0 SPAN_LOCATE=all ${QBAM} all"
add 215 ${NAME}_span3 "${BIO} W_SPAN=3.0 ${QBAM} all"
add 215 ${NAME}_L1 "${BIO} W_SPAN=1.0 S_LAYERS=28 T_LAYERS=36 ${QBAM} all"
add 215 ${NAME}_L2wide "${BIO} W_SPAN=1.0 S_LAYERS='19 28' T_LAYERS='27 36' ${QBAM} all"
add 215 ${NAME}_L3wide "${BIO} W_SPAN=1.0 S_LAYERS='20 24 28' T_LAYERS='28 32 36' ${QBAM} all"
add 215 ${NAME}_L3 "${BIO} W_SPAN=1.0 S_LAYERS='22 25 28' T_LAYERS='30 33 36' ${QBAM} all"
add 215 ${NAME}_L4 "${BIO} W_SPAN=1.0 S_LAYERS='19 22 25 28' T_LAYERS='27 30 33 36' ${QBAM} all"
# 5) sensitivity (Llama): span weight, then layers
add 240 ${SEL}_csd_trust_lr3e-4 "${OURS} W_SPAN=0 ${BAM}"
for w in 0.5 2 4; do
    add 250 ${SEL}_eventkd_csd_trust_lr3e-4_span${w} "${OURS} W_SPAN=${w} ${BAM}"
done
add 250 ${SEL}_eventkd_csd_trust_lr3e-4_Llast "${OURS} W_SPAN=1.0 S_LAYERS=16 T_LAYERS=32 ${BAM}"
add 250 ${SEL}_eventkd_csd_trust_lr3e-4_Lmid "${OURS} W_SPAN=1.0 S_LAYERS='8 12' T_LAYERS='16 24' ${BAM}"
add 250 ${SEL}_eventkd_csd_trust_lr3e-4_L3 "${OURS} W_SPAN=1.0 S_LAYERS='12 14 16' T_LAYERS='24 29 32' ${BAM}"

# a teacher whose weights are gone is trained again: its old log must not count as finished
if [ "${SMOKE:-0}" != 1 ]; then
    for t in ee_bkee ner_vlsp2021 re_vlsp2020; do
        log=log2/llama_vn_teacher_${t#*_}.log
        [ -f ${log} ] || continue
        python tools/best_lora.py results/llama3/vietnamese/sft_8B_${t} > /dev/null 2>&1 && continue
        echo "teacher ${t#*_}: no weights in results/llama3/vietnamese/sft_8B_${t}, training it again"
        mv ${log} ${log}.old
    done
fi

# a finished or failed teacher leaves its .end file (a skipped one too); the KD students start when all three are
# there and stop with a message if a teacher log has no finished run, instead of using a half-trained teacher
ENDS=("${TEACHER_LOGS[@]/%/.end}")
rm -f "${ENDS[@]}"
WAIT="until ls ${ENDS[*]} > /dev/null 2>&1; do sleep 20; done; "

QUEUE_LOGS=() QUEUE_PIDS=()
for gpu in "${GPU_LIST[@]}"; do
    mark=log2/.${PREFIX}run40_gpu${gpu}_started
    cmd=": > ${mark}; " names=""
    [ "${SMOKE:-0}" = 1 ] || cmd+="while pgrep -f '[.]run3[6-9]_gpu${gpu}_' > /dev/null; do sleep 300; done; "
    IFS=';' read -ra list <<< "${JOBS[$gpu]}"
    for job in "${list[@]}"; do
        name=${job%%|*} run=${job#*|}
        log=log2/${PREFIX}${name}.log
        end=""
        [[ ${name} == *_teacher_* ]] && end=": > ${log}.end; "
        if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && grep -q "WorkerState.SUCCEEDED" ${log} 2>/dev/null; then
            echo "skip ${name}: already finished (${log}); FORCE=1 runs it again"
            [[ ${name} == *_teacher_* ]] && : > ${log}.end
            continue
        fi
        start="GPU=${gpu} PORT=$((31800 + 10 * gpu + PORT_OFFSET)) ${run} > ${log} 2>&1; "
        if [[ ${run} == *TEACHER_HOME=${RESULTS}/llama3/* ]]; then
            cmd+="${WAIT}bad=\$(grep -L WorkerState.SUCCEEDED ${TEACHER_LOGS[*]}); "
            cmd+="if [ -n \"\${bad}\" ]; then echo \"not started, teacher did not finish:\" \${bad} > ${log}; else ${start}fi; "
        else
            cmd+="${start}${end}"
        fi
        QUEUE_LOGS+=("${log}") names+=" ${name}"
        rm -f ${log}
    done
    [ -z "${names}" ] && { echo "gpu${gpu}: nothing left"; continue; }
    rm -f ${mark}
    nohup bash -c "${cmd}" > /dev/null 2>&1 &
    pid=$!
    QUEUE_PIDS+=(${pid})
    # the runner hangs up the session as soon as this script exits; a queue still starting up dies then
    # without a log (see run.sh). Wait until the queue's own bash runs.
    for i in $(seq 50); do [ -f ${mark} ] && break; sleep 0.2; done
    if [ -f ${mark} ]; then
        echo "started gpu${gpu} (pid ${pid}):${names}"
    else
        echo "gpu${gpu} queue did not start within 10 s"
    fi
done

if [ ${#QUEUE_PIDS[@]} = 0 ]; then
    echo "every run40 job already finished; FORCE=1 runs them again"
    exit 0
fi
echo "results: grep -h 'RESULT test' ${QUEUE_LOGS[*]}"

# the logs also go to this console until every queue ends; if the runner stops this script, only the
# console copy stops, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2>/dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; done
kill ${TAIL} 2>/dev/null
echo "run40 queues finished"
