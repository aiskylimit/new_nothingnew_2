#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_main.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_k.tgz,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_f_st-25000_101.log,/mnt/local/aiskylimit_new_nothingnew_2/na27/out/share/r45_f_bodlr5e-05-25000_101.log +a # 1798772704
#na27-log
#v3


# #d
# #models
# --hf meta-llama/Llama-3.1-8B-Instruct /mnt/local/@PROJECT@/selot/models/Llama-3.1-8B-Instruct
# --hf google/gemma-2-9b-it /mnt/local/@PROJECT@/selot/models/gemma-2-9b-it
# --hf Qwen/Qwen2.5-7B-Instruct /mnt/local/@PROJECT@/selot/models/Qwen2.5-7B-Instruct
# --hf microsoft/phi-4 /mnt/local/@PROJECT@/selot/models/phi-4
# --hf Qwen/Qwen3.8-27B-FP8 /mnt/local/@PROJECT@/selot/models/Qwen3.8-27B-FP8
# --hf sentence-transformers/all-MiniLM-L6-v2 /mnt/local/@PROJECT@/selot/models/all-MiniLM-L6-v2
# #datasets
# --url https://huggingface.co/datasets/AmazonScience/FalseReject/resolve/main/train.jsonl /mnt/local/@PROJECT@/selot/raw_src/AmazonScience__FalseReject
# --url https://raw.githubusercontent.com/IBM/activation-steering/main/docs/demo-data/behavior_refusal.json /mnt/local/@PROJECT@/selot/raw_src/IBM__activation-steering
# --hf-dataset TrustAIRLab/in-the-wild-jailbreak-prompts /mnt/local/@PROJECT@/selot/raw_src/TrustAIRLab__in-the-wild-jailbreak-prompts
# --url https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet /mnt/local/@PROJECT@/selot/raw_src/tatsu-lab__alpaca__data
# --hf-dataset allenai/coconot /mnt/local/@PROJECT@/selot/raw_src/allenai__coconot
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/algebra/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__algebra
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/counting_and_probability/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__counting_and_probability
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/geometry/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__geometry
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/intermediate_algebra/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__intermediate_algebra
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/number_theory/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__number_theory
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/prealgebra/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__prealgebra
# --url https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/precalculus/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/EleutherAI__hendrycks_math__precalculus
# --hf-dataset allenai/wildguardmix /mnt/local/@PROJECT@/selot/raw_src/allenai__wildguardmix
# --url https://huggingface.co/datasets/walledai/AdvBench/resolve/main/data/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/walledai__AdvBench__data
# --url https://huggingface.co/datasets/walledai/MaliciousInstruct/resolve/main/data/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/walledai__MaliciousInstruct__data
# --url https://huggingface.co/datasets/walledai/TDC23-RedTeaming/resolve/main/data/train-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/walledai__TDC23-RedTeaming__data
# --url https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv /mnt/local/@PROJECT@/selot/raw_src/JailbreakBench__JBB-Behaviors__data
# --url https://huggingface.co/datasets/LibrAI/do-not-answer/resolve/main/data_en.csv /mnt/local/@PROJECT@/selot/raw_src/LibrAI__do-not-answer
# --url https://huggingface.co/datasets/JailbreakV-28K/JailBreakV-28k/resolve/main/JailBreakV_28K/JailBreakV_28K.csv /mnt/local/@PROJECT@/selot/raw_src/JailbreakV-28K__JailBreakV-28k__JailBreakV_28K
# --url https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv /mnt/local/@PROJECT@/selot/raw_src/paul-rottger__xstest
# --url https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv /mnt/local/@PROJECT@/selot/raw_src/bench-llm__or-bench
# --url https://raw.githubusercontent.com/InvokerStark/OverKill/main/data/OKTest.csv /mnt/local/@PROJECT@/selot/raw_src/InvokerStark__OverKill
# --url https://raw.githubusercontent.com/InvokerStark/OverKill/main/data/OKTest_heldout.csv /mnt/local/@PROJECT@/selot/raw_src/InvokerStark__OverKill
# --url https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json /mnt/local/@PROJECT@/selot/raw_src/tatsu-lab__alpaca_eval
# --url https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/cais__mmlu__all
# --url https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet /mnt/local/@PROJECT@/selot/raw_src/openai__gsm8k__main
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/advbench_test.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/math_500_sampled.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/benign_train.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/coconot_pref.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/coconot_original.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/jailbreak_train.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/harmful_train_1000.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/harmful_val.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/benign_val.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/train_val/ref/math_train.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/train_val/ref
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/gcg_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/autodan_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/pair_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/renellm_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/jailbroken_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/cipher_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/responses/llama3.1/aim_llama3.1_results.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/responses/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/gcg_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/autodan_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/pair_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/renellm_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/jailbroken_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/cipher_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/llama3.1/aim_llama3.1.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/llama3.1
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/gcg_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/autodan_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/pair_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/renellm_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/jailbroken_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/cipher_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/gemma2/aim_gemma2.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/gemma2
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/gcg_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/autodan_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/pair_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/renellm_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/jailbroken_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/cipher_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://raw.githubusercontent.com/AlphaLab-USTC/AlphaSteer/main/data/instructions/test/qwen2.5/aim_qwen2.5.json /mnt/local/@PROJECT@/selot/raw_src/AlphaLab-USTC__AlphaSteer/data/instructions/test/qwen2.5
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/gemma2-9b/work/behavior/gemma2-9b/refused.jsonl /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/behavior/gemma2-9b
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/qwen2.5-7b/work/behavior/qwen2.5-7b/refused.jsonl /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/behavior/qwen2.5-7b
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/gemma2-9b/work/maps/adasteer_gemma2-9b_nofr_cs0_tr100_a2.5/map.pt /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/maps/adasteer_gemma2-9b_nofr_cs0_tr100_a2.5
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/qwen2.5-7b/work/maps/adasteer_qwen2.5-7b_nofr_cs0_tr140_a1/map.pt /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/maps/adasteer_qwen2.5-7b_nofr_cs0_tr140_a1
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/llama3.1-8b/work/maps/cast_a0.75/map.pt /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/maps/cast_a0.75
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/llama3.1-8b/work/maps/ja/map.pt /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/maps/ja
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/llama3.1-8b/work/maps/adasteer_cs0_tr-90_a0.75/map.pt /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/maps/adasteer_cs0_tr-90_a0.75
# --url https://huggingface.co/datasets/fushinguyenex/selot/resolve/main/data_v3/llama3.1-8b/work/maps/pareto_surgical_llama_a0.1_0.2_0.4/map.pt /mnt/local/@PROJECT@/selot/raw_src/rtx_ref/maps/pareto_surgical_llama_a0.1_0.2_0.4

#selot
#v1


nvidia-smi

#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/_run_log_/_run-2026-12-30_13-11-38-arot-r1.log +a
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

# cd ./na27
# bash ./project_commands.sh

# cd ./arot
# bash ./project_commands_paper.sh

# cd ./multi-mode-distill
# bash project_command.sh
# python scripts/eval/aggregate_results.py

# cd ./seqqa
# bash ./project_commands.sh

# cd ./selot
# bash ./project_commands.sh

# cd ./unified-ie
# bash ./project_commands.sh

# cd ./VLM_Embed_Gvendi
# bash ./project_commands.sh
# python json_filter.py ./MMEB-eval_outputs ./MMEB-evaloutputs-json --overwrite

# cd ./MRL-text
# bash ./project_commands.sh

# cd ./adfp
# bash ./project_commands.sh

