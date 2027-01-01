#d
#models
--hf Qwen/Qwen2.5-1.5B /mnt/local/@PROJECT@/sbr-po/models/Qwen2.5-1.5B
--hf Qwen/Qwen2.5-3B /mnt/local/@PROJECT@/sbr-po/models/Qwen2.5-3B
--hf sunblaze-ucb/Qwen2.5-1.5B-GRPO-MATH-1EPOCH /mnt/local/@PROJECT@/sbr-po/models/paper_grpo_1.5b
--hf sunblaze-ucb/Qwen2.5-3B-GRPO-MATH-1EPOCH /mnt/local/@PROJECT@/sbr-po/models/paper_grpo_3b
#datasets
--url https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval/resolve/0530c78699ea5e8eb5530600900e1f328b48acad/data/train-00000-of-00001.parquet /mnt/local/@PROJECT@/sbr-po/data/math
--url https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet /mnt/local/@PROJECT@/sbr-po/data/gsm8k
--url https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl /mnt/local/@PROJECT@/sbr-po/data/math500
--url https://huggingface.co/datasets/zhangchenxu/zero-eval/resolve/84fbdeb55f95d312ff9b0894a203043bfc9cbc1b/crux/test-00000-of-00001.parquet /mnt/local/@PROJECT@/sbr-po/data/crux
--url https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/475d58ba0cc18a15fd5d4221f41919199e692331/data/test-00000-of-00001.parquet /mnt/local/@PROJECT@/sbr-po/data/mmlu_pro
--url https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/475d58ba0cc18a15fd5d4221f41919199e692331/data/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/sbr-po/data/mmlu_pro

#sbr-po-data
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

