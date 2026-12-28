#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r39_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r38_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r38_c_m1.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r38_s_m1.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r38_k.tgz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r37_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r37_w_grid4.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r37_c_grid4.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r37_c_L2.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r37_k.tgz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r36_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r36_w_fplain.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r36_c_fplain.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r36_f_drop.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r36_k.tgz +a # 1798446300
#na27-log
#v1



# sleep 15
kill -9 311227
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

# cd ./grit
# bash ./project_commands.sh

# cd ./na27
# bash ./project_commands.sh
