#2 -4 +a
#cat-last8-seed44
#v2

#d
#datasets
--hf-dataset OpenAssistant/oasst2 /mnt/local/@PROJECT@/na26/data/oasst2
--hf-dataset yimingzhang/novelty-bench /mnt/local/@PROJECT@/na26/data/novelty-bench
--hf-dataset liweijiang/infinite-chats-eval /mnt/local/@PROJECT@/na26/data/infinite-chats-eval
#models
--hf Qwen/Qwen3-8B /mnt/local/@PROJECT@/na26/models/Qwen3-8B
--hf allenai/Olmo-3-7B-Instruct /mnt/local/@PROJECT@/na26/models/Olmo-3-7B-Instruct
--hf ibm-granite/granite-3.3-8b-instruct /mnt/local/@PROJECT@/na26/models/granite-3.3-8b-instruct
--hf Qwen/Qwen3-1.7B-Base /mnt/local/@PROJECT@/na26/models/Qwen3-1.7B-Base
--hf HuggingFaceTB/SmolLM2-1.7B /mnt/local/@PROJECT@/na26/models/SmolLM2-1.7B
--hf microsoft/deberta-v3-large /mnt/local/@PROJECT@/na26/models/deberta-v3-large
--hf yimingzhang/deberta-v3-large-generation-similarity /mnt/local/@PROJECT@/na26/models/deberta-v3-large-generation-similarity
--hf Qwen/Qwen3-Embedding-0.6B /mnt/local/@PROJECT@/na26/models/Qwen3-Embedding-0.6B
--hf sentence-transformers/all-mpnet-base-v2 /mnt/local/@PROJECT@/na26/models/all-mpnet-base-v2

#na26-env
#v1


# kill -9 780730 780731
# sleep 15
nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/OS_VDKL/results/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/VLM_Embed_Gvendi/MMEB-evaloutputs-json/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/logs/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

# cd ./fai
# ls -dt /mnt/local/aiskylimit_new_nothingnew_2/OPSD/outputs/fai_opsd_qwen3_4b_4gpu_train_seed42_*/
# bash ./project_commands.sh --cat_last8 --model 4b

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# # python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite
# bash ./project_commands.sh

# cd ./BORD
# OS_VDKL_GPU_IDS=6,7 bash ./project_commands.sh
# bash ./project_commands_qwen_coder.sh

# cd ./OS_VDKL
# VLLM_WORKER_MULTIPROC_METHOD=spawn OS_VDKL_GPU_IDS=6,7 bash ./project_commands.sh
# bash ./project_commands_qwen_coder.sh

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./opsd
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh
