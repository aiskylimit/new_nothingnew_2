<<<<<<< HEAD
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_k.tgz +a # 1798818628
#na27-log
#v1
=======
#d
#datasets
--url https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/475d58ba0cc18a15fd5d4221f41919199e692331/data/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/sbr-po/data/mmlu_pro

#sbr-po-data
#v2
>>>>>>> c82b2edd (download missing mmlu-pro file)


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

# cd ./na27
# bash ./project_commands.sh



# cd ./arot
# bash ./project_commands_paper.sh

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

