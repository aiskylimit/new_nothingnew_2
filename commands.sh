#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/offline_olmo_seeds_b200/final_results.json
#alerd
#v6

cd SpectralGuidedLearning
/mnt/local/uvenvs/spectral_guided_learning/bin/python phase2_report.py --table --only iwc-gain-l05-b8-lora-qwen25-7b,iwc-gain-l05-b8-lora-qwen3-8b
/mnt/local/uvenvs/spectral_guided_learning/bin/python phase2_report.py --answer-steps

# cd ./offline_olmo_seeds_b200
# bash ./project_commands.sh

# cd ./offline_olmo_seeds_b200_rev
# bash ./project_commands.sh

nvidia-smi
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/talas_vlm_embed/MMEB-evaloutputs-json-v2/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

# cd ./OpenED
# bash ./project_commands_23.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

# cd ./learn2follow
# bash ./project_commands.sh

# cd ./contra-kd-datdvt
# bash ./project_commands.sh

# cd ./cred
# bash ./project_commands.sh

# cd ./opsd
# bash ./project_commands.sh

# cd ./talas_vlm_embed
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh
