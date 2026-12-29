#d
#datasets
--url https://huggingface.co/datasets/ChilleD/SVAMP/resolve/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef/test.json /mnt/local/@PROJECT@/na27/x/t_sv1
--url https://huggingface.co/datasets/ChilleD/SVAMP/resolve/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef/train.json /mnt/local/@PROJECT@/na27/x/t_sv2
--url https://huggingface.co/datasets/EleutherAI/asdiv/resolve/8f95807222d87b4c688c3c22a6ba2801e1fa03e2/asdiv/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_as
--url https://huggingface.co/datasets/ChilleD/MultiArith/resolve/144d44c3fb87c0b9097ac9593c789e716a282e3e/test.json /mnt/local/@PROJECT@/na27/x/t_ma1
--url https://huggingface.co/datasets/ChilleD/MultiArith/resolve/144d44c3fb87c0b9097ac9593c789e716a282e3e/train.json /mnt/local/@PROJECT@/na27/x/t_ma2
--url https://huggingface.co/datasets/qintongli/GSM-Plus/resolve/3b708db57b96a16e8e3368ed2956990c0809440e/data/testmini-00000-of-00001.jsonl /mnt/local/@PROJECT@/na27/x/t_gp
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/algebra/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_alg
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/counting_and_probability/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_cou
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/geometry/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_geo
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/intermediate_algebra/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_int
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/number_theory/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_num
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/prealgebra/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_prealg
--url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/precalculus/test-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/t_precal
#models
#1 +60
#na27-r45e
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

# cd ./selot
# bash project_commands_gpu01.sh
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

cd ./na27
bash ./project_commands.sh
