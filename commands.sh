#d
#datasets
--url https://github.com/cozheyuanzhangde/compose-cl/archive/6139ba35d8fe14a21a0a7ec8ebfa15e0ddd3df30.tar.gz /mnt/local/@PROJECT@/seqqa/data/compose-cl
--url https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet /mnt/local/@PROJECT@/seqqa/data/wikitext
--url https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet /mnt/local/@PROJECT@/seqqa/data/gsm8k
#models
--hf Qwen/Qwen3-4B-Base /mnt/local/@PROJECT@/seqqa/models/Qwen3-4B-Base

#arot-log
#v2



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
