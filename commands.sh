#1 +10
#log
#v2



nvidia-smi
kill_tree() {
  local pid=$1
  kill -STOP "$pid" 2>/dev/null                      # đóng băng để nó không sinh thêm tiến trình mới
  for child in $(pgrep -P "$pid"); do kill_tree "$child"; done
  kill -9 "$pid" 2>/dev/null
}

for p in $(pgrep -f "project_commands\.sh"); do kill_tree "$p"; done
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

# cd ./adfp
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh
