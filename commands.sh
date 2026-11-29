#1 +60
#unified
#v2


nvidia-smi
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/talas_vlm_embed/MMEB-evaloutputs-json-v2/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

cd ./unified-ie
PROJECT_DIR="."

for name in processed_data.zip mt_v2.zip specific_domain.zip vietnamese.zip; do
    src="$PROJECT_DIR/$name/$name"
    tmp="$PROJECT_DIR/.$name.tmp"

    if [ ! -f "$src" ]; then
        echo "Missing: $src"
        exit 1
    fi

    if [ -e "$tmp" ]; then
        echo "Temporary file already exists: $tmp"
        exit 1
    fi
done

for name in processed_data.zip mt_v2.zip specific_domain.zip vietnamese.zip; do
    src="$PROJECT_DIR/$name/$name"
    tmp="$PROJECT_DIR/.$name.tmp"
    dest="$PROJECT_DIR/$name"

    mv "$src" "$tmp" || exit 1
    rmdir "$PROJECT_DIR/$name" || {
        mv "$tmp" "$src"
        echo "Directory is not empty: $PROJECT_DIR/$name"
        exit 1
    }
    mv "$tmp" "$dest" || exit 1
done

echo "Done!"

bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh

# cd ./cred
# bash ./project_commands.sh

# cd ./opsd
# bash ./project_commands.sh

# cd ./talas_vlm_embed
# bash ./project_commands.sh

# cd ./grit
# bash ./project_commands.sh
