#1 +90
#arot-paper-r1
#v1


nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/_run_log_/_run-2026-12-30_13-11-38-arot-r1.log +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/VLM_Embed_Gvendi/MMEB-evaloutputs-json/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/log2/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# cd ./na27
# bash ./project_commands.sh

# AROT: xem run cu, cat ket qua cu, dung run cu neu con chay (chi tien trinh cua moi truong arot), roi chay 2 phuong phap moi
AROT_OUT=/mnt/local/aiskylimit_new_nothingnew_2/arot/output
echo "== RUN CU"; tail -n 15 "$AROT_OUT/analyze/progress.log" || true
[ -f "$AROT_OUT/download.zip" ] && cp -n "$AROT_OUT/download.zip" "$AROT_OUT/old_run1.zip" || true
pkill -TERM -f "^/mnt/local/uvenvs/arot/bin/python src/run.py" || true
sleep 15
pkill -KILL -f "^/mnt/local/uvenvs/arot/bin/python" || true
sleep 3
pgrep -af "^/mnt/local/uvenvs/arot/bin/python" || echo "AROT DA DUNG HET"
nvidia-smi
cd ./arot
bash ./project_commands_paper.sh

# cd ./na27
# bash ./project_commands.sh



# cd ./na27
# bash ./project_commands.sh

# cd ./multi-mode-distill
# bash project_command.sh
# python scripts/eval/aggregate_results.py

# cd ./seqqa
# bash ./project_commands.sh

# cd ./selot
# bash ./project_commands.sh

# cd ./arot
# bash ./project_commands.sh report

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh
# python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

