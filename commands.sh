#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r28_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r28_n_ouro14.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r28_n_ouro26.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r28_n_dense26.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r28_k.tgz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r23_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r23_ouro14_k.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r23_k.tgz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r30_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r30_v_dense14.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r30_v_dense26.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r30_t_dense14.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r30_t_dense26.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r30_k.tgz +a # 1798295402
#na27-log
#v1


# kill -9 780730 780731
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

# cd ./fai
# # ls -dt /mnt/local/aiskylimit_new_nothingnew_2/OPSD/outputs/fai_opsd_qwen3_4b_4gpu_train_seed42_*/
# bash ./project_commands.sh --cat_last8 --model 4b --cat-utility-aware


# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite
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

cd ./na27
bash ./project_commands.sh
