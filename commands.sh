#2 +a
#random-opsd
#v2

# cd SpectralGuidedLearning
# PY=/mnt/local/uvenvs/spectral_guided_learning/bin/python
# # 7B / 8B: default (tau 1, lambda 0.5; batch 32 and batch 8) vs tau 1, lambda 0.7, clip 3 (+ the 1.5B c3 runs)
# $PY phase2_report.py --table --only iwc-gain-l05-lora-qwen,iwc-gain-l05-b8-lora-qwen,iwc-gain-t1-l07-c3
# # 1.5B run 1 sweep: every tau / lambda / clip setting
# echo; $PY scripts/report_run1.py
# # runs not scored yet: the stage they are in and the last log lines
# for tag in iwc-gain-t1-l05-c3-r1-qwen-1.5b-s1k iwc-gain-t1-l07-c3-r1-qwen-1.5b-s1k \
#            iwc-gain-t1-l07-c3-b8-lora-qwen25-7b-s1k iwc-gain-t1-l07-c3-b8-lora-qwen3-8b-s1k; do
#   if [ -f rebuttal/tune/results/$tag/summary.json ]; then echo "== $tag: xong"; continue; fi
#   log=$(ls -t rebuttal/tune/logs/$tag-*.log 2>/dev/null | head -1)
#   echo "== $tag: chưa xong, log mới nhất: ${log:-(chưa có)}"
#   [ -n "$log" ] && { ls -l --time-style=+%F_%T "$log" | awk '{print "   sửa lúc", $6}'; tail -n 3 "$log" | cut -c1-200; }
# done
# for d in run1-clip 7b-8b-c3; do
#   log=$(ls -t rebuttal/tune/logs/driver-$d-*.log 2>/dev/null | head -1)
#   [ -n "$log" ] && { echo "== driver: $log"; grep -E "waiting|start|FAILED|failed" "$log" | tail -n 4 | cut -c1-200; }
# done
# nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv -i 6,7
# cd ..

nvidia-smi
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/talas_vlm_embed/MMEB-evaloutputs-json-v2/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/logs/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

# cd ./unified-ie
# bash ./project_commands.sh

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
