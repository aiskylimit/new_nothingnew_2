#d
#datasets
--url https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/arc
--url https://huggingface.co/datasets/allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/main/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/obqa
--url https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/s_mmlu
--url https://huggingface.co/datasets/tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/s_csqa
--url https://huggingface.co/datasets/google/boolq/resolve/35b264d03638db9f4ce671b711558bf7ff0f80d5/data/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/s_boolq
--url https://huggingface.co/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/s_hswag
--url https://huggingface.co/datasets/allenai/winogrande/resolve/01e74176c63542e6b0bcb004dcdea22d94fb67b5/winogrande_debiased/validation-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/s_wino
--url https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/x/s_gsm
--url https://rome.baulab.info/data/dsets/counterfact.json /mnt/local/@PROJECT@/na27/x/cf
#models
--hf ByteDance/Ouro-2.6B /mnt/local/@PROJECT@/na27/models/ouro26
--hf ByteDance/Ouro-1.4B /mnt/local/@PROJECT@/na27/models/ouro14
--hf Qwen/Qwen2.5-1.5B-Instruct /mnt/local/@PROJECT@/na27/models/dense14
--hf Qwen/Qwen2.5-3B-Instruct /mnt/local/@PROJECT@/na27/models/dense26

#na27-env

# #d
# #datasets
# --hf-dataset TIGER-Lab/MMEB-train /mnt/local/@PROJECT@/VLM_Embed_Gvendi/vlm2vec_train/MMEB-train
# --hf-dataset VoCuc/vlm-teacher-embedding /mnt/local/@PROJECT@/VLM_Embed_Gvendi/datasets
# --hf-dataset TIGER-Lab/MMEB-eval /mnt/local/@PROJECT@/VLM_Embed_Gvendi/vlm2vec_eval/MMEB-eval
# --url https://huggingface.co/VoCuc/en_core_web_sm/resolve/main/en_core_web_sm.zip /mnt/local/@PROJECT@/VLM_Embed_Gvendi/en_core_web_sm.zip
# --url https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip /mnt/local/@PROJECT@/VLM_Embed_Gvendi/vlm2vec_external/flickr30k
# --url https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr_annotations_30k.csv /mnt/local/@PROJECT@/VLM_Embed_Gvendi/vlm2vec_external/flickr30k
# #models
# --hf raghavlite/B3_Qwen2_2B /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/B3_Qwen2_2B
# --hf raghavlite/B3_Qwen2_7B /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/B3_Qwen2_7B
# --hf apple/FastVLM-0.5B /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/FastVLM-0.5B
# --hf llava-hf/llava-onevision-qwen2-0.5b-ov-hf /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/llava-onevision-qwen2-0.5b-ov-hf
# --hf Qwen/Qwen2-VL-2B-Instruct /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/Qwen2-VL-2B-Instruct
# --hf Qwen/Qwen2-VL-7B-Instruct /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/Qwen2-VL-7B-Instruct
# --hf Qwen/Qwen2.5-VL-3B-Instruct /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/Qwen2.5-VL-3B-Instruct
# --hf Qwen/Qwen3-VL-Embedding-8B /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/Qwen3-VL-Embedding-8B
# --hf OpenGVLab/InternVL-14B-Flickr30K-FT-364px /mnt/local/@PROJECT@/VLM_Embed_Gvendi/models/InternVL-14B-Flickr30K-FT-364px

#na26-gpu
#v1


# kill -9 780730 780731
# sleep 15
nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/OS_VDKL/results/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/VLM_Embed_Gvendi/MMEB-evaloutputs-json/ +a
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
# bash ./project_commands.sh --cat_last8 --model 4b --cat-utility-aware

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# # python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite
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
