#d
#datasets
--url https://huggingface.co/datasets/VoCuc/UltraInteract-Infer/resolve/main/Qwen/Qwen2.5-14B-Instruct/generated_train.jsonl /mnt/local/@PROJECT@/multi-mode-distill/data/raw/Qwen/Qwen2.5-14B-Instruct/
--url https://huggingface.co/datasets/VoCuc/UltraInteract-Infer/resolve/main/Qwen/Qwen3-4B-Instruct-2507/generated_train.jsonl /mnt/local/@PROJECT@/multi-mode-distill/data/raw/Qwen/Qwen3-4B-Instruct-2507/
--url https://huggingface.co/datasets/VoCuc/UltraInteract-Infer/resolve/main/google/gemma-3-4b-it/generated_train.jsonl /mnt/local/@PROJECT@/multi-mode-distill/data/raw/google/gemma-3-4b-it/
--url https://huggingface.co/datasets/VoCuc/UltraInteract-Infer/resolve/main/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/generated_train.jsonl /mnt/local/@PROJECT@/multi-mode-distill/data/raw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/
--hf-dataset openbmb/UltraInteract_sft /mnt/local/@PROJECT@/multi-mode-distill/data/raw/openbmb_UltraInteract_sft
--hf-dataset openai/gsm8k /mnt/local/@PROJECT@/multi-mode-distill/data/eval/gsm8k
--hf-dataset qintongli/GSM-Plus /mnt/local/@PROJECT@/multi-mode-distill/data/eval/gsm_plus
--hf-dataset EleutherAI/hendrycks_math /mnt/local/@PROJECT@/multi-mode-distill/data/eval/hendrycks_math
--hf-dataset google-research-datasets/mbpp /mnt/local/@PROJECT@/multi-mode-distill/data/eval/mbpp
--hf-dataset allenai/sciq /mnt/local/@PROJECT@/multi-mode-distill/data/eval/sciq
--hf-dataset cais/mmlu /mnt/local/@PROJECT@/multi-mode-distill/data/eval/mmlu
--hf-dataset TIGER-Lab/MMLU-Pro /mnt/local/@PROJECT@/multi-mode-distill/data/eval/mmlu_pro
--hf-dataset SaylorTwift/bbh /mnt/local/@PROJECT@/multi-mode-distill/data/eval/bbh
--hf-dataset HuggingFaceH4/MATH-500 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/math500
--hf-dataset math-ai/amc23 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/amc23
--hf-dataset math-ai/aime24 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/aime24
--hf-dataset math-ai/aime25 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/aime25
--hf-dataset math-ai/aime26 /mnt/local/@PROJECT@/multi-mode-distill/data/eval/aime26
--hf-dataset TIGER-Lab/TheoremQA /mnt/local/@PROJECT@/multi-mode-distill/data/eval/theoremqa
--hf-dataset ChilleD/SVAMP /mnt/local/@PROJECT@/multi-mode-distill/data/eval/svamp
--hf-dataset EleutherAI/asdiv /mnt/local/@PROJECT@/multi-mode-distill/data/eval/asdiv
--hf-dataset Idavidrein/gpqa /mnt/local/@PROJECT@/multi-mode-distill/data/eval/gpqa
--url https://raw.githubusercontent.com/huggingface/evaluate/v0.4.6/metrics/code_eval/code_eval.py /mnt/local/@PROJECT@/multi-mode-distill/data/eval/code_eval/
--url https://raw.githubusercontent.com/huggingface/evaluate/v0.4.6/metrics/code_eval/execute.py /mnt/local/@PROJECT@/multi-mode-distill/data/eval/code_eval/
#models
--hf Qwen/Qwen2.5-1.5B /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen2.5_1.5B
--hf Qwen/Qwen2.5-1.5B-Instruct /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen2.5_1.5B-Instruct
--hf Qwen/Qwen2.5-14B-Instruct /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen2.5_14B-Instruct
--hf Qwen/Qwen2.5-0.5B-Instruct /mnt/local/@PROJECT@/multi-mode-distill/models/Qwen/Qwen2.5-0.5B-Instruct
--hf google/gemma-2-9b-it /mnt/local/@PROJECT@/multi-mode-distill/models/google_gemma-2-9b-it
--hf google/gemma-2-2b-it /mnt/local/@PROJECT@/multi-mode-distill/models/google_gemma-2-2b-it
--hf google/gemma-3-1b-it /mnt/local/@PROJECT@/multi-mode-distill/models/google_gemma-3-1b-it
--hf google/gemma-3-4b-it /mnt/local/@PROJECT@/multi-mode-distill/models/google_gemma-3-4b-it

#na27-r54
#v2


# sleep 15
nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/_run_log_/_run-2026-12-30_13-11-38-arot-r1.log +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/OS_VDKL/results/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/VLM_Embed_Gvendi/MMEB-evaloutputs-json/ +a
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/unified-ie/log2/ +a

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=WARN

cd ./na27
bash ./project_commands.sh

#cd ./na27
#bash ./project_commands.sh

# cd ./seqqa
# bash ./project_commands.sh

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python ./talas_vlm_embed/multi_gpu_v2.py

# cd ./selot
# bash ./project_commands.sh

# cd ./arot
# bash ./project_commands.sh report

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
