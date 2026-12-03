#d
#datasets
--hf-dataset openai/gsm8k /mnt/local/@PROJECT@/adfp/datasets/gsm8k
--hf-dataset OpenAssistant/oasst1 /mnt/local/@PROJECT@/adfp/datasets/oasst1
#models
--hf deepseek-ai/DeepSeek-R1-Distill-Qwen-7B /mnt/local/@PROJECT@/adfp/models/DeepSeek-R1-Distill-Qwen-7B
--hf Qwen/Qwen2.5-3B /mnt/local/@PROJECT@/adfp/models/Qwen2.5-3B
--hf meta-llama/Llama-3.2-3B /mnt/local/@PROJECT@/adfp/models/Llama-3.2-3B

#MRL
#v2


nvidia-smi
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/talas_vlm_embed/MMEB-evaloutputs-json-v2/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/logs/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

# cd ./fai
# # ls -dt /mnt/local/aiskylimit_new_nothingnew_2/OPSD/outputs/fai_opsd_qwen3_4b_4gpu_train_seed42_*/
# bash ./project_commands.sh
# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./opsd
# bash ./project_commands.sh

# cd ./talas_vlm_embed
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh
