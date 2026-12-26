#!/usr/bin/env bash
cd "$(dirname "$0")"; R=/mnt/local/aiskylimit_new_nothingnew_2/na27
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false LP_BASE=$R LP_OUT=$R/out/r22
source /mnt/local/uvenvs/na27/bin/activate; nvidia-smi -i 7 --query-gpu=memory.used --format=csv; tail -n 2 $R/out/r23/logs/*_k.log | cut -c1-420
timeout 900 python c1.py 2>&1 | grep -v "Loading weights" | tee $R/out/r22/logs/chk.log; nvidia-smi -i 7 -q -d ECC | grep -iE "uncorr|corr" | sort | uniq -c | head; exit 0
