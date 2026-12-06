#d
#models
--hf MiniLLM/teacher-gpt2-1.5B /mnt/local/@PROJECT@/os_vdkl/models/teacher-gpt2-1.5B
--hf MiniLLM/init-gpt2-120M /mnt/local/@PROJECT@/os_vdkl/models/init-gpt2-120M
--hf openai-community/gpt2 /mnt/local/@PROJECT@/os_vdkl/models/gpt2-base
--hf Qwen/Qwen2.5-Coder-7B-Instruct /mnt/local/@PROJECT@/os_vdkl_qwen_coder/models/Qwen2.5-Coder-7B-Instruct
--hf Qwen/Qwen2.5-Coder-1.5B-Instruct /mnt/local/@PROJECT@/os_vdkl_qwen_coder/models/Qwen2.5-Coder-1.5B-Instruct
#datasets
--hf-dataset MiniLLM/dolly-processed /mnt/local/@PROJECT@/os_vdkl/processed_data/dolly
--hf-dataset MiniLLM/openwebtext-processed /mnt/local/@PROJECT@/os_vdkl/processed_data/openwebtext/gpt2/512/10M
--hf-dataset MiniLLM/dolly /mnt/local/@PROJECT@/os_vdkl/data/dolly
--hf-dataset MiniLLM/self-inst /mnt/local/@PROJECT@/os_vdkl/data/self-inst
--hf-dataset MiniLLM/Vicuna /mnt/local/@PROJECT@/os_vdkl/data/vicuna
--hf-dataset MiniLLM/sinst /mnt/local/@PROJECT@/os_vdkl/data/sinst
--hf-dataset MiniLLM/uinst /mnt/local/@PROJECT@/os_vdkl/data/uinst
--hf-dataset nickrosh/Evol-Instruct-Code-80k-v1 /mnt/local/@PROJECT@/os_vdkl_qwen_coder/data/wizardcoder
--hf-dataset openai/openai_humaneval /mnt/local/@PROJECT@/os_vdkl_qwen_coder/data/humaneval
--hf-dataset google-research-datasets/mbpp /mnt/local/@PROJECT@/os_vdkl_qwen_coder/data/mbpp

#cat-p80l4L5
#v8

# sleep 15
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
# bash ./project_commands.sh --cat_last4

# cd ./unified-ie
# bash ./project_commands.sh

cd ./VLM_Embed_Gvendi
bash ./project_commands.sh

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./opsd
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh
