# *f*-Divergence Self-Play for Tabular Anomaly Detection via Large Language Models (ICML 2026)

<div align="center">

[![License](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/ICML-Paper-b31b1b.svg)](https://icml.cc/virtual/2026/poster/63240)
[![Code](https://img.shields.io/badge/Code-PyTorch-50a3b2.svg)](.)
[![Conference](https://img.shields.io/badge/ICML-2026-blue)](https://icml.cc/Conferences/2026)

<h3>Official PyTorch implementation of the ICML 2026 paper.</h3>

![Poster](./assets/poster.png)

</div>

## 📖 Abstract

Anomaly detection in tabular data poses significant challenges because the features are heterogeneous: a row mixes numerical, categorical, and textual attributes, which makes a meaningful representation of normality difficult to learn. Recent work serializes each row as a text sequence and fine-tunes a language model, but the adaptation is **one-shot supervised fine-tuning** and gives only a limited signal for tightening that description of normality.

We propose **DiSPaT**, a self-play fine-tuning framework that strengthens the model’s understanding of normal data. Building on *f*-divergence minimization, we derive a tight approximation that connects the training objective to the gap between real normal data and model-generated samples. At each iteration, the current policy generates synthetic samples that serve as pseudo-anomalies, while a critic discriminator learns to distinguish them from real normal samples. This signal drives the policy update, so the model distribution moves toward the true normal-data distribution. In the final objective the critic is absorbed into an implicit log-ratio, and each iteration reduces to a single optimization step.

**Key Contributions:**
*   **Theory:** Minimize the *f*-divergence between normal data and the model’s generations, instead of stopping at one-shot supervised fine-tuning.
*   **Algorithm:** A self-play loop with an implicit critic. Each iteration is one optimization step, with no anomaly labels.
*   **Experiments:** On mixed-type benchmarks, DiSPaT outperforms recent LLM-based and specialized deep detectors. Ablations on iteration depth and the choice of divergence support the self-play update.

## 📌 Table of Contents
- [Installation](#-installation)
- [Data Preparation](#-data-preparation)
- [Running Experiments](#-running-experiments)
- [Citation](#-citation)
- [License](#-license)

## 🛠 Installation

The experiments in the paper were run on 2× NVIDIA A100 and 2× NVIDIA L40. This release uses Python 3.10 and PyTorch 2.4.0 with CUDA 12.1.

1. **Create the environment:**

```bash
conda create -n dispat python=3.10 -y
conda activate dispat
```

2. **Install PyTorch, then the remaining dependencies:**

```bash
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`deepod` still declares `torch<1.13.1`, which conflicts with the PyTorch version above. Install the baseline packages without their dependencies:

```bash
pip install deepod==0.4.1 pyod==1.0.0 tf-keras==2.16.0 --no-deps
```

## 📂 Data Preparation

Run both commands from the repository root.

```bash
python download_main_datasets.py
python download_odds_datasets.py
```

`download_main_datasets.py` fetches `ecoli`, `lymphography`, and `20news-0` through `20news-5`. Place these three files by hand, then run the script again:

*   **[Vehicle Insurance Fraud Detection](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection):** `carclaims.csv` at `dataset/vifd/carclaims.csv`
*   **[Real or Fake Job Posting](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction):** `fake_job_postings.csv` at `dataset/fakejob/fake_job_postings.csv`
*   **[UCI seismic-bumps](https://archive.ics.uci.edu/ml/machine-learning-databases/00266/seismic-bumps.arff):** `seismic-bumps.arff` at `dataset/seismic/seismic-bumps.arff`

`download_odds_datasets.py` fetches the 30 ODDS datasets. Either script prints the names that are still missing.

## 🚀 Running Experiments

Run from the repository root. `TRAIN_GPUS` and `INFERENCE_GPUS` select the devices and default to `0`.

The mixed-type scripts expect an AnoLLM checkpoint at `exp/<dataset>/semi_supervised/split1/split0/models/` and stop when it is absent. Train it with `--n_splits 1` before those scripts. `scripts/oods_results/run_odds_dispat.sh` trains the checkpoint itself when it is missing.

```bash
python SFT/train_anollm.py \
    --dataset vifd \
    --model smol-360 \
    --max_steps 2000 \
    --batch_size 16 \
    --binning standard \
    --setting semi_supervised \
    --n_splits 1 \
    --split_idx 0

TRAIN_GPUS=0 INFERENCE_GPUS=0 bash scripts/main_results/run_dispat_vifd.sh
```

Use the same supervised-fine-tuning command for the other mixed-type datasets, with the step count and batch size of that script. `fakejob` uses 20000 steps and batch size 4. `ecoli` uses batch size 4. The remaining mixed-type scripts use 2000 steps and batch size 16.

| Benchmark | Command |
| :--- | :--- |
| **Vehicle** | `bash scripts/main_results/run_dispat_vifd.sh` |
| **Fake Job** | `bash scripts/main_results/run_dispat_fakejob.sh` |
| **Seismic** | `bash scripts/main_results/run_dispat_seismic.sh` |
| **Ecoli** | `bash scripts/main_results/run_dispat_ecoli.sh` |
| **Lymphography** | `bash scripts/main_results/run_dispat_lymphography.sh` |
| **20 Newsgroups** (`20news-0`–`20news-5`) | `bash scripts/main_results/run_dispat_20news.sh` |
| **ODDS** (30 datasets) | `bash scripts/oods_results/run_odds_dispat.sh` |

The released scripts use SmolLM-360M, learning rate `5e-5`, KL divergence, β `0.1`, ε `0.02`, self-play iterations 0 through 3, and 21 column permutations at evaluation. The ODDS script sets the batch size per dataset.

### Ablations

Both scripts run on `vifd` and need the AnoLLM checkpoint above.

```bash
bash scripts/f_divergence/run_dispat_fdiv.sh
bash scripts/clamping_threshold/run_dispat_epsilon.sh
```

The first script compares `identity`, `kl`, `reverse_kl`, and `squared_hellinger`. The second compares ε in `{0.01, 0.02, 0.05, 0.1}`.

## 📚 Citation

If you find our work or this codebase helpful, please consider citing:

```bibtex
@inproceedings{vuong2026fdivergence,
  title     = {$f$-Divergence Self-Play for Tabular Anomaly Detection via Large Language Models},
  author    = {Hoang Tran Vuong and Linh Ngo Van and Dang Nguyen and Thin Nguyen and Phuoc Nguyen and Mehrtash Harandi and Trung Le},
  booktitle = {Forty-third International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=YobXoHXLS7}
}
```

## 📜 License

This project is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
