#d
#datasets
--url https://huggingface.co/datasets/akariasai/PopQA/resolve/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv /mnt/local/@PROJECT@/na27/data/popqa
--url https://huggingface.co/datasets/yimingzhang/novelty-bench/resolve/8d78adfc3896716724c6d8a8ad202bc77b8e3dff/data/curated-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/data/novelty-bench
--url https://huggingface.co/datasets/yimingzhang/novelty-bench/resolve/8d78adfc3896716724c6d8a8ad202bc77b8e3dff/data/wildchat-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/data/novelty-bench
--url https://huggingface.co/datasets/liweijiang/infinite-chats-eval/resolve/1f493be0c11cd20ef9fcb8d1f146fd2e7fc8889e/data/train-00000-of-00001.parquet /mnt/local/@PROJECT@/na27/data/infinite-chats-eval
--url https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/179dd21fc55192153d94adb0e0ce8f69e222bf75/data/train-00000-of-00001-88ba0162028a73fc.parquet /mnt/local/@PROJECT@/na27/data/oasst2
--url https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/179dd21fc55192153d94adb0e0ce8f69e222bf75/data/validation-00000-of-00001-1deeef95c3248fe0.parquet /mnt/local/@PROJECT@/na27/data/oasst2
--url https://raw.githubusercontent.com/iesl/protoqa-data/c6c5696cd0cc18d990499a431c2923cef8003104/data/dev/dev.scraped.jsonl /mnt/local/@PROJECT@/na27/data/protoqa
--url https://raw.githubusercontent.com/iesl/protoqa-data/c6c5696cd0cc18d990499a431c2923cef8003104/data/dev/dev.crowdsourced.jsonl /mnt/local/@PROJECT@/na27/data/protoqa
--url https://nlp.cs.princeton.edu/projects/entity-questions/dataset.zip /mnt/local/@PROJECT@/na27/data/entityq
#models
--hf ByteDance/Ouro-2.6B /mnt/local/@PROJECT@/na27/models/ouro26
--hf ByteDance/Ouro-1.4B /mnt/local/@PROJECT@/na27/models/ouro14
--url https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/resolve/6422280d08bb8453a133c022ef110d6fdef41559/params.json /mnt/local/@PROJECT@/na27/models/judge
--url https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/resolve/6422280d08bb8453a133c022ef110d6fdef41559/tekken.json /mnt/local/@PROJECT@/na27/models/judge
--url https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/resolve/6422280d08bb8453a133c022ef110d6fdef41559/config.json /mnt/local/@PROJECT@/na27/models/judge
--url https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/resolve/6422280d08bb8453a133c022ef110d6fdef41559/generation_config.json /mnt/local/@PROJECT@/na27/models/judge
--url https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/resolve/6422280d08bb8453a133c022ef110d6fdef41559/consolidated.safetensors /mnt/local/@PROJECT@/na27/models/judge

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
