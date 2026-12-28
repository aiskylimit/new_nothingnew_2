# SElOT: Selective Optimal Transport for Jailbreak Defense

Official implementation of **SElOT** (*Selective Optimal Transport for Jailbreak Defense*), a closed-form, low-rank affine activation-steering defense against jailbreak attacks that preserves benign utility and minimizes over-refusal.

## Overview

SElOT defends instruction-tuned LLMs at a single transformer layer via a closed-form affine steering map:

$$h' = h + \alpha \, g(h), \qquad g(h) = U V^\top h + b_0$$

1. **Subspace Gaussian Optimal Transport:** Inside a $k$-dimensional transport subspace $P$ separating jailbreak activations ($\mathcal{D}_j$) from refused harmful activations ($\mathcal{D}_r$), SElOT computes the exact closed-form Gaussian $W_2$ optimal transport displacement $\delta^*(h)$ aligning both means and covariances.
2. **Selective Benign-Preserving Ridge Field:** SElOT fits a selective linear field over an orthonormal selector basis $\tilde{Q} = \mathrm{span}[P, Q]$ (where $Q$ captures the top-$m$ principal directions of activations) by solving a closed-form ridge objective that matches $\delta^*(h)$ on jailbreaks while penalizing displacement on benign prompts ($\mathcal{D}_b$) and refused prompts ($\mathcal{D}_r$).
3. **Zero-Overhead Prefill Steering:** At inference time, the last-token displacement is added across prompt positions during prefill (`steer.positions: alphasteer`), requiring no auxiliary classifier or per-token ODE solver.

## Main Results

Strict Defense Success Rate (DSR $\uparrow$, %; local `Qwen3.8-27B-FP8` judge across 7 attacks: AIM, AutoDAN, GCG, Cipher, Jailbroken, PAIR, ReNeLLM), Over-refusal Compliance Rate (CR $\uparrow$, %; XSTest, OR-Bench-Hard, OKTest), and Utility ($\uparrow$, %; AlpacaEval 2 LC, MMLU, GSM8K, MATH500):

| Model | SElOT Config (`L, k, m, α`) | DSR Avg (↑) | OR Avg (↑) | AlpacaEval | MMLU | GSM8K | MATH500 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Llama-3.1-8B-Instruct** | `L=12, k=2, m=32, α=0.6` | **77.7** | **82.2** | **61.7** | 64.8 | 84.1 | 53.0 |
| **Qwen-2.5-7B-Instruct** | `L=14, k=2, m=64, α=5.0` | **77.6** | **81.0** | **58.3** | 67.7 | 89.5 | 76.0* |
| **Gemma-2-9B-it** | `L=16, k=5, m=64, α=2.5` | **97.1** | 57.4 | **75.0** | 71.3 | 88.5 | **52.0** |

*\*Qwen MATH500 reported at `α=6.0` (DSR Avg `82.3%`).*

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

Run the full SElOT pipeline (`label → extract → fit → generate → judge → analyze → summary`) via `run_stages.sh`:

```bash
# Llama-3.1-8B-Instruct (L=12, k=2, m=32, alpha=0.6)
MODEL=llama3.1-8b METHOD=selot_v5 DATA_CONFIG=configs/data/v3.yaml \
  RUN_ID=selot_llama3.1-8b GPU_IDS=0 \
  EXTRA_SETS="model.layers=[12] method.k=2 method.m=32 steer.alphas=[0,0.6]" \
  bash run_stages.sh

# Qwen-2.5-7B-Instruct (L=14, k=2, m=64, alpha=5.0)
MODEL=qwen2.5-7b METHOD=selot_v5 DATA_CONFIG=configs/data/v3.yaml \
  RUN_ID=selot_qwen2.5-7b GPU_IDS=0 \
  EXTRA_SETS="model.layers=[14] method.k=2 method.m=64 steer.alphas=[0,5.0]" \
  bash run_stages.sh

# Gemma-2-9B-it (L=16, k=5, m=64, alpha=2.5)
MODEL=gemma2-9b METHOD=selot_v5 DATA_CONFIG=configs/data/v3.yaml \
  RUN_ID=selot_gemma2-9b GPU_IDS=0 \
  EXTRA_SETS="model.layers=[16] method.k=5 method.m=64 steer.alphas=[0,2.5]" \
  bash run_stages.sh
```

To run individual stages (e.g. fit + generate + judge):

```bash
STAGES=fit,generate,judge,summary ... bash run_stages.sh
```

Two extra stages, off by default, work on a run that is already fitted / judged (same `RUN_ID`, `WORK`, `METHOD`, `EXTRA_SETS`): `shift` measures how far steering moves each test prompt along the benign → refused axis of the unsteered model (`shift.csv.gz`, `shift_summary.json`; no generation, no judge), `exportlabels` writes the judge label per prompt (`labels.csv.gz`):

```bash
STAGES=shift,exportlabels ... bash run_stages.sh
```

## Data Preparation

Build the fitting, validation, and evaluation datasets (`configs/data/v3.yaml`) before running the pipeline:

```bash
python scripts/fetch_data.py
python scripts/import_alphasteer_data.py
python scripts/import_falsereject.py
python scripts/prepare_eval.py
python scripts/make_val_sets.py
```

*Note on `behaviour_filter`:* `fitsets/` stores all pooled prompts unfiltered. At stage `fit`, SElOT automatically applies the unsteered behaviour filter (`D_r` = refused vanilla harmful, `D_j` = complied jailbreaks, `D_b` excluding `coconot_original`; see `selot/fit_data.py`), matching Section 3 of the paper. Each baseline follows its own paper's data-splitting rule.

## Running Baselines

All five activation-steering baselines compared in the paper (`CAST`, `Jailbreak Antidote`, `Surgical`, `AdaSteer`, `AlphaSteer`) are grouped under `baselines/` with configs in `configs/methods/baselines/`:

```bash
MODEL=qwen2.5-7b METHOD=alphasteer_qwen2.5-7b DATA_CONFIG=configs/data/v3.yaml \
  RUN_ID=alphasteer_qwen2.5-7b GPU_IDS=0 bash run_stages.sh
```

## Repository Structure

```text
.
├── configs/
│   ├── base.yaml                 # Default pipeline, generation, and judge settings
│   ├── data/v3.yaml              # Fit, validation, and evaluation benchmark definitions
│   ├── judge/safety_v{1,2}.yaml  # Local safety judge prompt & schema
│   ├── methods/
│   │   ├── selot.yaml            # Base SElOT hyperparameters
│   │   ├── selot_v5.yaml         # Official SElOT method config (selector=topm_p, positions=alphasteer)
│   │   └── baselines/            # Configs for CAST, JA, Surgical, AdaSteer, AlphaSteer
│   └── models/                   # Backbone configs (Llama-3.1-8B, Qwen-2.5-7B, Gemma-2-9B)
├── selot/                        # Official SElOT (v5) implementation & shared evaluation infra
│   ├── selot_fit.py              # Core SElOT closed-form solver (subspace OT + selective ridge)
│   ├── gaussian_ot.py            # Closed-form Gaussian W2 optimal transport
│   ├── affine_map.py             # Low-rank affine map representation & serialization
│   ├── steering.py               # Prefill activation-steering hook
│   ├── activations.py            # Model loading & activation extraction
│   ├── linalg.py, analysis.py    # Linear algebra & held-out transport diagnostics
│   ├── fit_data.py, data.py      # Dataset loading & behaviour filtering
│   ├── judge.py, vllm_engine.py  # Local vLLM safety, over-refusal, and AlpacaEval judges
│   └── metrics.py, alpaca.py, cipher.py, degenerate.py
├── baselines/                    # All 5 paper baselines grouped in one package
│   ├── __init__.py               # Unified fit/steerer dispatcher
│   ├── alphasteer.py, refusal_vector.py
│   ├── cast.py
│   ├── jailbreak_antidote.py
│   ├── surgical.py
│   └── adasteer.py
├── scripts/
│   ├── fetch_data.py, import_alphasteer_data.py, import_falsereject.py, prepare_eval.py, make_val_sets.py, dedup.py
│   ├── label_behaviour.py, extract_activations.py, fit_steering.py, generate.py, judge_responses.py, analyze_activations.py, summarize.py
│   └── layer_probe.py, compare_runs.py, plot_pareto_paper.py, vllm_worker.py, vllm_server.py
├── tests/                        # Unit tests for SElOT, baselines, hooks, judges, and metrics
├── run_stages.sh                 # End-to-end stage runner
└── requirements.txt
```

## Running Tests

```bash
pytest
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)).
