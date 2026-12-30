#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_k.tgz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_f_tail-25000-c1_101.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_f_tail2-25000_101.log +a # 1798646641
#na27-log
#v1

source /mnt/local/uvenvs/seqqa/bin/activate

# sleep 15
# kill -9 810245 810350 811120 811139
#nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/OS_VDKL/results/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/VLM_Embed_Gvendi/MMEB-evaloutputs-json/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/log2/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

#cd ./na27
#bash ./project_commands.sh

#cd ./na27
#bash ./project_commands.sh

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

# cd ./selot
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

# cd ./arot
# bash ./project_commands.sh

# cd ./na27
# bash ./project_commands.sh
