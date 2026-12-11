# Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models


<p align="center">
<a href="https://arxiv.org/pdf/2601.18734v3"><img src="https://img.shields.io/badge/arXiv-2601.18734-b31b1b.svg"></a>
<a href="https://siyan-zhao.github.io/blog/2026/opsd/"><img src="https://img.shields.io/badge/Blog-Post-blue.svg"></a>
</p>

---
## Overview

**On-Policy Self-Distillation (OPSD)** trains a single model to act as both student and teacher by conditioning on different contexts — the student sees only the problem, while the teacher additionally sees the ground-truth solution — and performs token-level distribution matching along the student's own on-policy trajectories.


## Updates

- **Mar 18, 2026**: Released updated code. 

  (1) Fixed chat template and zero2 bugs (see [template issue](https://github.com/huggingface/trl/issues/5241)), we re-ran experiments with updated results (detailed results & ablations updated on arxiv/blog). The fixes yield improved OPSD performance, most notably on Qwen3-1.7B.

  (2) Added a new training stabilization strategy 🚀: per-token point-wise KL clipping. We find style tokens (such as 'wait', 'think') can exhibit 6–15× higher KL divergence than math-related tokens, and dominates the training signal. Clipping stablizes training and improves performance.


-  **Mar 3, 2026**: Initial code release.

## Installation


```bash
bash setup_env.sh
source /mnt/local/uvenvs/fai/bin/activate
```
Training uses PyTorch SDPA for attention.

The code uses `trl`'s experimental GOLD trainer as a base.

## Repository Structure

```
├── opsd_trainer.py          # OPSDTrainer: core self-distillation trainer
├── data_collator.py         # Data collator for self-distillation
├── opsd_train.py            # OPSD training entry point
├── sft_train.py             # SFT baseline training entry point
├── grpo_train.py            # GRPO baseline training entry point
├── accelerate.yaml          # Accelerate/DeepSpeed ZeRO-2 config
├── requirements.txt         # Pinned Python packages
├── setup_env.sh             # Create the Python environment
├── experiment_settings.env  # Reproduction settings and explicit overrides
├── download.txt             # Models and datasets required by the offline server
├── project_commands.sh      # Prepare, train, evaluate, and aggregate
├── scripts/
│   ├── run_training.sh      # Shared SFT/GRPO/OPSD launcher
│   ├── run_sft.sh           # SFT wrapper
│   └── run_grpo.sh          # GRPO wrapper
└── eval/
    ├── evaluate_math.py     # Evaluation script (vLLM)
    ├── run_eval_matrix.sh   # Full checkpoint/benchmark matrix
    └── summarize_results.py # CSV/JSON aggregation
```

## Offline Reproduction

The training and evaluation workflow does not access hosted models, datasets, experiment trackers, or Hub uploads. Download the assets listed in `download.txt` before moving the project to the server. Run `bash setup_env.sh` to create `/mnt/local/uvenvs/fai` and install the pinned dependencies before running `project_commands.sh`. The initial environment setup requires package-index access or a populated Python wheel cache.

```bash
bash project_commands.sh
```

This prepares missing datasets, trains FAI-OPSD on Qwen3-4B with seed 42, then evaluates the saved checkpoints sequentially on AIME25, AIME26, and HMMT25. Training uses GPUs `0,1`, and each evaluation uses the same two GPUs (`TP=2`). Use `--model 1.7b` to select Qwen3-1.7B instead. Pass the `Training output:` directory as the only argument to skip training and evaluate an existing run. `math-verify==0.8.0` is pinned in `environment.yml` and used to grade all benchmarks including HMMT25.

## Experiment Settings

The authoritative executable configuration is `experiment_settings.env`.

| Setting | Qwen3-4B | Qwen3-8B |
|---|---:|---:|
| GPUs | 2 | 2 |
| Per-GPU batch | 8 | 4 |
| Gradient accumulation | 2 | 4 |
| Effective batch | 32 | 32 |
| Learning rate | 5e-6 | 5e-6 |
| LoRA rank / alpha | 64 / 128 | 64 / 128 |

GRPO uses a smaller per-GPU microbatch of 2 with 8 gradient-accumulation steps on two GPUs (effective batch 32). This bounds the memory used to score its 8 long generations per prompt while retaining the 16,000-token completion limit. SFT and OPSD keep the per-GPU batch sizes above.

Paper-aligned method settings:

- SFT: 100 steps and maximum sequence length 16,000.
- GRPO: 500 steps, 8 generations per prompt, maximum completion length 16,000, and reference KL beta 0.
- OPSD: 100 steps, one generation per prompt, default maximum completion length 2,048 (the paper setting was 1,024), forward KL, full vocabulary, fixed initial-policy teacher, student thinking off, and teacher thinking on.
- Checkpoint evaluation: SFT at step 100; GRPO at steps 400, 425, 450, and 500; OPSD at steps 25, 50, 75, and 100. GRPO checkpoints are saved every 25 steps so the requested checkpoints exist. The paper evaluates OPSD every 20 steps, does not state the GRPO interval, and reports GRPO peak performance within 500 steps.
- Evaluation: thinking mode, 38,912 maximum new tokens, and 12 solutions per problem.
- Active benchmarks: AIME25, HMMT25, plus the requested MathArena AIME26 extension. AIME24 is retained as a commented option in `download.txt` and `eval/run_eval_matrix.sh`.

Explicit user overrides relative to the paper are training/evaluation `temperature=1.0`, `top_p=1.0`, and disabled top-k (`top_k=0`). The custom OPSD and evaluation paths convert disabled top-k to vLLM's `-1`; TRL GRPO accepts `0` directly as disabled. The paper reports OPSD temperature 1.1, GRPO temperature 1.2, and evaluation top-p 0.95. The paper does not disclose the pointwise clipping threshold; this workflow preserves the released main-run values of 0.05 for 4B and 0.06 for 8B.

Results are written locally under `results/`. `results_table.md` contains the complete model/method/checkpoint table and is also printed after evaluation. `best_results.csv` selects checkpoints by `selected_paper_average` over the currently enabled paper tasks AIME25 and HMMT25; `extended_average` additionally includes AIME26.

### FAI-OPSD: teacher-only reference attention intervention

To train and evaluate from the repository root:

```bash
bash fai/project_commands.sh
```

Use `bash fai/project_commands.sh --cat` to train and evaluate intra-reference CAT-OPSD v2 on Qwen3-4B. CAT keeps the previous layer's FAI donor rule (`FAI_LAMBDA=1.0` by default for CAT), but redistributes rather than zeroing attention. It updates question grounding from the same weights used for the value product. More-grounded reference tokens can receive mass even if they are donors themselves. A donor with receiver weight at most `1e-12` does not transfer. Each head/query transfer is capped at 50% of its original reference attention. Layer 1 and non-prediction rows stay unchanged. FAI-only zeroing stats are not written for CAT. The loss and evaluation path are identical for both methods.

This copy trains FAI-OPSD on Qwen3 with each problem's own solution. The detached teacher selects reference tokens by head-mean diagonal attention greater than `FAI_LAMBDA / reference_position` (`FAI_LAMBDA=5.0` by default). The next layer zeros those reference contributions only at valid prediction queries, after softmax and without renormalization. Student rollout, loss, teacher update rule and evaluation are unchanged. FAI requires Qwen3, a fast tokenizer, and `reason_first=False`. `bash fai/project_commands.sh <training-output-dir>` is eval-only.

Use `--fai_last4` to apply that same teacher-only mask only in the final four layers. Candidates are still computed in every layer: the first active layer uses candidates from its preceding layer (`l` selects tokens for `l+1`). For a 28-layer model, indices 24–27 (layers 25–28) are active. The default remains full FAI with lambda 5.0; `FAI_LAMBDA` can still override lambda. CAT cannot be combined with `--fai_last4`. The mode is recorded in `fai_stats.jsonl` as `fai_last4` and `mask_layers_1based`.

Use `bash fai/project_commands.sh --cat_last4` for CAT v2 transport only in the teacher's final four layers (33–36 on the default Qwen3-4B), with lambda 5.0 by default. Grounding and donor candidates are still computed from preceding layers; `--cat` alone keeps full CAT with lambda 1.0. `cat_stats.jsonl` records `transport_layers_1based` and `cat_enabled_here`, and the trainer prints separate `cat/mean_*_last4` averages over enabled layers.

Use `bash fai/project_commands.sh --cat_last8` for the final eight layers (29–36 on Qwen3-4B), with the same lambda 5.0 default and `cat/mean_*_last8` averages. The default training rollout cap is 2048 tokens and CAT uses rho 0.5.

Use `bash fai/project_commands.sh --cat_full_layer` for CAT across all teacher layers, using the same donor/grounding rules and default lambda 5.0 as last4/last8. Layer 1 initializes donors and grounding; actual transport runs in layers 2–36 on Qwen3-4B because donors come from the preceding layer. This differs from the legacy `--cat` flag only in its default lambda (legacy: 1.0), output tag (`cat_v2_full_layer`), and explicit `cat_full_layer` stats field. `FAI_LAMBDA` can override lambda. Choose only one of `--cat_full_layer`, `--cat_last4`, and `--cat_last8`. Train and eval seeds are both 42.

Use `bash fai/project_commands.sh --cat-suppress` (alias `-cat-supress`) for CAT-Suppress. For a matched ablation, add `--cat-suppress` to the same CAT command and keep the model, layer selection, and lambda fixed. On identical attention and grounding inputs, both modes select the same feasible donors and compute the same capped removal. CAT-Suppress discards that mass without redistributing or renormalizing, so the attention row sum drops by exactly the removed mass. Runs have a `_suppress` tag and `cat_stats.jsonl` identifies the method as `cat_suppress`.

Add `--cat-utility-aware` to a CAT command to allocate the same budget by expected grounding gain. For each head and query, CAT ranks feasible donors by the grounding gain expected under their existing transport distribution and fills each donor's capacity in that order, with a partial allocation at the budget boundary. The flag pairs with CAT layer presets and CAT-Suppress. Runs have a `_utility_aware` tag.


Server commands (run after provisioning the environment, models, and datasets):

```bash
# Default FAI, lambda 5.
bash fai/project_commands.sh --model 4b

# FAI in the final four teacher layers, lambda 5.
FAI_LAMBDA=5.0 bash fai/project_commands.sh --fai_last4 --model 4b

# Qwen3-1.7B variant.
FAI_LAMBDA=5.0 bash fai/project_commands.sh --fai_last4 --model 1.7b

# Evaluate an existing run; no last4 flag is needed for evaluation.
bash fai/project_commands.sh /absolute/path/to/training-output-dir
```

`fai_stats.jsonl` is written beside the checkpoints (disable with `FAI_LOG_STATS=0`). Each row pools one logging window across all GPUs. It includes the mean reference/valid rollout lengths, answer-span coverage, and per-layer:

- Actual blocked token counts and fractions. The last complete `\boxed{...}` in each reference defines the answer span; its complement defines reasoning only for references with a detected box. Missing denominators are `null`.
- Pre-mask attention mass on the reference and the removed portion, averaged over the same valid query–head pairs. `removed_reference_mass_ratio` divides pooled removed mass by pooled reference mass.
- Histogram-approximated quantiles of diagonal self-attention, the threshold, and the candidate score (`reference_position × diagonal`). `candidate_fraction_by_lambda` estimates coverage at thresholds `0.5, 1, 2, 5, 10, 20, 50` **on the current run's hidden states**. These candidates are for the next layer; this does not predict what a full run under another lambda will do.

CAT writes `cat_stats.jsonl` instead, also beside the checkpoints and controlled by `FAI_LOG_STATS`. Per layer it records transported mass (absolute and relative to reference mass), the fraction of query heads that transport, feasible and infeasible donor edges, reference mass before and after transport, numerical conservation errors, and grounding gain. Mass statistics refer to the FP32 post-softmax transport, before the cast to the model dtype. Step, lambda, beta, rho, and mean reference and valid rollout lengths are recorded per window. Teacher log-probability shifts against an unmodified teacher are not logged; that comparison requires a separate forward.

Each CAT logging window records `binding_rows`, `feasible_rows`, and `binding_rate` per layer and across layers. A head/query row counts as binding when feasible donor mass exceeds the cap by more than `1e-8`. The denominator counts rows with positive feasible donor mass. Utility-aware runs also record `mean_utility_gain_proportional`, `mean_utility_gain_utility_aware`, and `mean_utility_gain_improvement` over those same feasible rows. Both gains use the same attention row and donor utilities. In a suppression run these are allocation objectives under the transport distribution, while `mean_grounding_gain` measures the actual change after dropping mass. The trainer logs the pooled metrics under `cat/`.

## Historical Upstream Results

The following tables are retained from the upstream repository for reference. The executable offline workflow in this fork supports Qwen3-4B and Qwen3-8B.

### Evaluation Results across Tasks on Qwen3-1.7B

## Thinking Mode Eval:

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 51.5% |
| 25 | 51.4% |
| 50 | 52.8% |
| 75 | 54.4% |
| 100 | 57.2% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 36.7% |
| 25 | 42.5% |
| 50 | 43.9% |
| 75 | 40.6% |
| 100 | 41.1% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 23.1% |
| 25 | 24.7% |
| 50 | 27.8% |
| 75 | 26.9% |
| 100 | 29.2% |

</td>
</tr>
</table>
</div>

> **Evaluation settings:** temperature=1.0, thinking mode enabled, max new tokens=38912, top-p=none, top-k disabled, min-p=0, presence penalty=0, num samples=12

**Reproducibility note:** The results above report Avg@12 using a single seed run, so some variation across runs is expected. We acknowledge that multi-seed evaluation should be adopted and more reliable. For reference, the authors of [OP²SD](https://github.com/MBZUAI-reasoninglab/OP2SD#results-snapshot) have independently evaluated OPSD across 4 decoding seeds; their results may serve as a helpful reference.


## Non-Thinking Mode

OPSD can also run in non-thinking setting where both the Qwen student and teacher are enabled_thinking=False during training (`--student_thinking False --teacher_thinking False`) and evaluated with non-thinking inference (`--no_thinking`), with faster evaluation time than thinking mode.

The non-thinking numbers below are historical upstream ablations and are not part of `project_commands.sh`.

### Evaluation Results with Non-Thinking Mode across Models

#### Qwen3-8B (`--jsd_token_clip 1e-7`)

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 26.4% |
| 50 | 49.7% |
| 75 | 45.3% |
| 100 | 38.3% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 19.7% |
| 50 | 35.0% |
| 75 | 26.9% |
| 100 | 27.5% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 10.8% |
| 50 | 18.3% |
| 75 | 17.5% |
| 100 | 15.3% |

</td>
</tr>
</table>
</div>

#### Qwen3-4B (`--jsd_token_clip 1e-6`)

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 23.1% |
| 50 | 20.3% |
| 75 | 27.5% |
| 100 | 31.1% |
| 150 | 32.8% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 21.4% |
| 50 | 21.4% |
| 75 | 20.8% |
| 100 | 21.1% |
| 150 | 21.9% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 10.8% |
| 50 | 11.1% |
| 75 | 13.1% |
| 100 | 16.4% |
| 150 | 14.4% |

</td>
</tr>
</table>
</div>

#### Qwen3-1.7B (`--jsd_token_clip 1e-6`)

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 11.9% |
| 50 | 15.0% |
| 75 | 13.9% |
| 100 | 12.5% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 9.2% |
| 50 | 6.2% |
| 75 | 8.3% |
| 100 | 8.1% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 5.0% |
| 25 | 7.2% |
| 50 | 5.8% |
| 75 | 5.0% |

</td>
</tr>
</table>
</div>

> **Evaluation settings:** temperature=1.0, non-thinking mode, num samples=12.



## Key OPSD arguments

| Argument | Default | Description |
|---|---|---|
| `--fixed_teacher` | `False` | Fix the teacher to the initial policy (step 0). Requires --use_peft. Note ❗ If you disable PEFT, the teacher will keep updating at every training step, which may make training unstable. Our main results use the fixed teacher, which is currently implemented with LoRA adapter weights. |
| `--use_tinker_loss` | `False` | Use sampled-token policy-gradient objective instead of full-vocabulary JSD. More memory efficient. Currently no clipped implemented for this variant, could be unstable. |
| `--max_completion_length` | 2048 in this workflow | Student generation length for distillation. |
| `--beta` | — | Interpolation weight for the JSD mixture distribution. Beta=0 means forward KL and 1 means reverse KL. |
| `--jsd_token_clip` | 0.05 | Clip the point-wise JSD loss contributions to a maximum value before summing over vocabulary (i.e., clipping is applied point-wise, not to the vocabulary-summed loss). This can improve stability by preventing stylistic tokens from dominating the training signal. Note when clipping is applied, the loss can be negative due to positive KL summand being capped. | 
| `--reason_first` | `False` | Prepend an explicit rationalization to the teacher context before distillation. |
| `--run_config` | `None` | Custom local name suffix for the output directory. |

### SFT Baseline

See [`scripts/run_sft.sh`](scripts/run_sft.sh).

### GRPO Baseline

See [`scripts/run_grpo.sh`](scripts/run_grpo.sh).

### Acknowledgements
Our implementation builds on [TRL GOLD Trainer](https://huggingface.co/docs/trl/gold_trainer). We sincerely thank [@simran135](https://github.com/simran135) and [@beanie00](https://github.com/beanie00) for identifying the prompt template bugs and the zero-2 issue, respectively!

## Citation
If you find this useful, please consider citing:
```bibtex
@article{zhao2026self,
  title={Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models},
  author={Zhao, Siyan and Xie, Zhihui and Liu, Mengchen and Huang, Jing and Pang, Guan and Chen, Feiyu and Grover, Aditya},
  journal={arXiv preprint arXiv:2601.18734},
  year={2026}
}
```
