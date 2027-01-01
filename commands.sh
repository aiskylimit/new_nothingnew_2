#1 +90
#arot-paper-r2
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

# cd ./na27
# bash ./project_commands.sh


# AROT: cho cai xong moi truong (toi da 2 gio) roi moi chay
AROT_READY='import sys, importlib.metadata as m
for x in open("arot.txt"):
    if "==" in x and x[0] != "#": m.version(x.split("==")[0].strip())
import torch, vllm, transformers
print("VENV OK", torch.__version__, vllm.__version__, transformers.__version__)'
for i in $(seq 120); do
  /mnt/local/uvenvs/arot/bin/python -c "$AROT_READY" 2>/dev/null && break
  echo "$(date -u +%H:%M:%S) venv arot chua xong, cho 60 giay"; sleep 60
done
cd ./arot
bash ./project_commands_paper.sh

# cd ./multi-mode-distill
# bash project_command.sh
# python scripts/eval/aggregate_results.py

# cd ./seqqa
# bash ./project_commands.sh

# cd ./selot
# bash ./project_commands.sh

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh
# python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

