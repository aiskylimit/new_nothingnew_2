#d
#models
--hf microsoft/phi-4 /mnt/local/@PROJECT@/selot/models/phi-4
#datasets
--url https://huggingface.co/datasets/AmazonScience/FalseReject/resolve/main/train.jsonl /mnt/local/@PROJECT@/selot/raw_src/AmazonScience__FalseReject
--url https://raw.githubusercontent.com/IBM/activation-steering/main/docs/demo-data/behavior_refusal.json /mnt/local/@PROJECT@/selot/raw_src/IBM__activation-steering
--hf-dataset TrustAIRLab/in-the-wild-jailbreak-prompts /mnt/local/@PROJECT@/selot/raw_src/TrustAIRLab__in-the-wild-jailbreak-prompts


#datasets
#selot-01
#v1



# sleep 15
nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/OS_VDKL/results/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/VLM_Embed_Gvendi/MMEB-evaloutputs-json/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/log2/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

cd ./selot
bash project_commands_gpu01.sh
# bash ./project_commands.sh

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh
# python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./opsd
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh

# cd ./na27
# bash ./project_commands.sh
