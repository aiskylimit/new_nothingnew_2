#d
#datasets
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/algebra/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_alg
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/counting_and_probability/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_cou
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/geometry/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_geo
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/intermediate_algebra/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_int
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/number_theory/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_num
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/prealgebra/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_prealg
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/precalculus/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/h_precal
#models
--hf Qwen/Qwen2.5-14B-Instruct /mnt/local/@PROJECT@/na27/models/q14
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/r10/k/ouro26/gjoint_23.jsonl,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/r10/k/ouro26/gjoint_23.meta.json +a # 1798156881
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

cd ./VLM_Embed_Gvendi
# python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite
bash ./project_commands.sh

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
