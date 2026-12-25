#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/pack/r15/part.sums,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/pack/r15/all.tar.gz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/r15/logs/main.log +a # 1798203604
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


cd ./unified-ie
cd ./log2
tail -n +1 \
  bio_sel_random_shuf_e10_eventkd_rkl_trustb.log \
  bio_sel_random_shuf_e10_eventkd_srkl_trustb.log \
  general_full_ours_trust_kd0.5_lr3e-4.log \
  general_full_ours_trust_kd0.7_lr3e-4.log \
  general_sel_random_shuf_e10_csd_trust_lr3e-4.log \
  general_sel_random_shuf_e10_eventkd_csd_lr3e-4.log \
  vn_sel_random_shuf_e10_csd_trusth_lr5e-4.log \
  vn_sel_random_shuf_e10_eventkd_csd_lr5e-4_span2.log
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

# # cd ./na26
# cd ./na26 && bash ./project_commands.sh
# cd ./na26 && bash ./info.sh
# cd ./na26 && bash ./info.sh

# cd ./na27
# cd ./na27 && bash ./project_commands.sh r1
# bash ./na27/files.sh
# bash ./na27/bundle.sh bs B__ouro26__protoqa B__ouro14__protoqa A__ouro26__popqa_dev A__ouro14__popqa_dev manifest
# cd ./na32 && bash ./project_commands.sh r6
# cd ./na32 && bash ./parts.sh r5
# cd ./na33 && bash ./project_commands.sh r7
# cd ./na35 && CUDA_VISIBLE_DEVICES=7 bash ./project_commands.sh r9
# cd ./na36 && CUDA_VISIBLE_DEVICES=7 bash ./project_commands.sh r10

# cd ./na42
# CUDA_VISIBLE_DEVICES=7 bash ./project_commands.sh
