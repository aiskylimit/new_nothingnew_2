# BORD ROUGE-L vs WASD Table 3 (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, protocol B)

Mean ± std over evaluation seeds 10, 20, 30, 40, 50. Paper rows from WASD (arXiv:2610.07706).

| Method | Dolly | SelfInst | Vicuna | S-NI | UnNI | Avg |
|---|---:|---:|---:|---:|---:|---:|
| Teacher (paper) | 26.93 | 14.77 | 16.43 | 27.19 | 31.43 | 23.35 |
| GKD (paper) | 23.86 | 11.21 | 14.63 | 19.43 | 22.28 | 18.28 |
| TAID (paper) | 25.44 | 12.55 | 16.65 | 24.45 | 26.70 | 21.16 |
| DistiLLM (SKL) (paper) | 25.39 | 12.42 | 16.21 | 25.13 | 26.94 | 21.22 |
| DistiLLM (SRKL) (paper) | 25.10 | 12.01 | 17.40 | 25.39 | 26.40 | 21.26 |
| ABKD (paper) | 26.15 | 12.56 | 17.24 | 27.07 | 29.03 | 22.41 |
| CSD (paper) | 25.91 | 12.97 | 16.80 | 26.90 | 28.51 | 22.22 |
| AMiD (paper) | 26.39 | 14.18 | 16.81 | 29.11 | 30.78 | 23.45 |
| WASD (paper) | 27.07 | 14.34 | 17.25 | 29.60 | 31.86 | 24.02 |
| **Base Student (gpt2-base)** | **18.40** ± 0.79 | **9.15** ± 0.65 | **11.58** ± 0.55 | **14.84** ± 3.41 | **18.23** ± 2.05 | **14.44** |
| **Phase-1 Expert 0** | **23.86** ± 0.10 | **11.96** ± 0.37 | **13.96** ± 0.41 | **25.54** ± 1.31 | **26.11** ± 0.42 | **20.29** |
| **Phase-1 Expert 1** | **23.85** ± 0.32 | **12.26** ± 0.39 | **14.13** ± 0.42 | **25.99** ± 1.37 | **26.66** ± 0.53 | **20.58** |
| **Phase-1 Expert 2** | **23.60** ± 0.30 | **11.96** ± 0.16 | **13.86** ± 0.31 | **25.19** ± 1.64 | **26.51** ± 0.36 | **20.22** |
| **Phase-1 Merged Subspace Sum (best lam*=0.333333)** | **23.83** ± 0.17 | **12.10** ± 0.14 | **13.82** ± 0.49 | **25.71** ± 1.50 | **26.52** ± 0.45 | **20.40** |
| **Phase-1 Merged (TIES)** | **23.83** ± 0.24 | **12.20** ± 0.18 | **14.11** ± 0.46 | **25.68** ± 1.44 | **26.68** ± 0.45 | **20.50** |
| **Phase-2 Final (B_bord_abl_B2_p2_anchor_teacher)** | **22.99** ± 0.45 | **11.18** ± 0.20 | **14.68** ± 0.43 | **20.50** ± 1.40 | **24.16** ± 0.34 | **18.70** |

## Difference from WASD (paper)

| Method | Dolly | SelfInst | Vicuna | S-NI | UnNI | Avg |
|---|---:|---:|---:|---:|---:|---:|
| Base Student (gpt2-base) | -8.67 | -5.19 | -5.67 | -14.76 | -13.63 | -9.58 |
| Phase-1 Expert 0 | -3.21 | -2.38 | -3.29 | -4.06 | -5.75 | -3.74 |
| Phase-1 Expert 1 | -3.22 | -2.08 | -3.12 | -3.61 | -5.20 | -3.45 |
| Phase-1 Expert 2 | -3.47 | -2.38 | -3.39 | -4.41 | -5.35 | -3.80 |
| Phase-1 Merged Subspace Sum (best lam*=0.333333) | -3.24 | -2.24 | -3.43 | -3.89 | -5.34 | -3.63 |
| Phase-1 Merged (TIES) | -3.24 | -2.14 | -3.14 | -3.92 | -5.18 | -3.52 |
| Phase-2 Final (B_bord_abl_B2_p2_anchor_teacher) | -4.08 | -3.16 | -2.57 | -9.10 | -7.70 | -5.32 |

## BORD Theorem Verification & Conclusion Dashboard

| Check | Status | Measured Evidence |
|---|---|---|
| Theorem 4.3 (Anti-Tail Bound) | **WARN** | `q_rest_mean=0.0787 vs p_rest=0.0020; q_rest_max=0.1151 vs bound=0.0020; rkl_expert_gap=0.0894` |
| Theorem 4.1 & Prop 4.5 (Mode Splitting) | **PASS** | `jsd_top=0.08844, entropy_gain=0.11595, gamma=0.500` |
| Theorem 4.6 (Bi-Orthogonal Merge) | **WARN** | `a_ortho=0.00764, b_ortho=0.12709, pythagoras_ratio=1.6072 (ideal ~1.0), svd_rank_retention=0.3957` |
| Bridge Merge Quality (No Loss Barrier) | **PASS** | `SubspaceSum - Mean(Experts) = +0.03, vs_TIES=-0.10` |
| Prop 4.7 (Phase-2 Group-Mixture Consolidation) | **WARN** | `Phase2 - SubspaceSum = -1.69, Total_vs_Base=+4.26` |

## Stage-by-Stage Gain Breakdown (Avg ROUGE-L)

| Metric | Value |
|---|---:|
| `experts_mean_avg_rougeL` | 20.36 |
| `experts_best_label` | Phase-1 Expert 1 |
| `experts_best_avg_rougeL` | 20.58 |
| `experts_spread_avg_rougeL` | 0.35 |
| `delta_phase1_mean_vs_base` | +5.92 |
| `delta_phase1_best_vs_base` | +6.14 |
| `delta_subspace_sum_vs_mean_expert` | +0.03 |
| `delta_subspace_sum_vs_best_expert` | -0.18 |
| `delta_subspace_sum_vs_ties` | -0.10 |
| `delta_phase2_refine_vs_subspace_sum` | -1.69 |
| `delta_total_final_vs_base` | +4.26 |

## Phase-1 Bridge & Bi-Orthogonal Subspace Sum Diagnostics

- `a_ortho_mean=0.007645`, `b_ortho_mean=0.127092`, `bi_ortho_total=0.134737`
- `pythagoras_norm_ratio=1.607213` (ideal ~1.0 = zero cancellation), `svd_effective_rank_retention=0.395695`
- Mean pairwise expert cosine (global): `0.305772`
- Expert relative norms `||dW_k||/||W_0||`: `[0.017256, 0.018714, 0.016805]` | `cos(sum, experts)=[0.73535, 0.758641, 0.713758]`
- Selected Bridge init: `merged_sum_invK` (`lam*=0.333333`), Phase-2 anchor: `teacher`

## Phase-1 Training Tail-Window Diagnostics

```json
{
  "num_logged_steps": 446,
  "tail_window": 20,
  "l_group_rkl": 3.994213,
  "l_rkl": 4.038432,
  "jsd_top": 0.088438,
  "gamma": 0.5,
  "r_bi_ortho": 0.09362,
  "a_ortho": 0.012203,
  "b_ortho": 0.081417,
  "q_rest_mean": 0.078687,
  "q_rest_max": 0.11514,
  "p_rest_mean": 0.002008,
  "rkl_expert_min": 3.99344,
  "rkl_expert_max": 4.082839,
  "rkl_expert_gap": 0.089399,
  "entropy_gain": 0.115945,
  "student_entropy": 0.742474,
  "teacher_entropy": 0.146917,
  "lora_delta_rms": 0.004004
}
```

## Phase-2 Training Tail-Window Diagnostics

```json
{
  "num_logged_steps": 1785,
  "tail_window": 20,
  "student_entropy": 1.317011,
  "teacher_entropy": 0.015334,
  "fkl_teacher": 1.351402,
  "rkl_anchor": 4.117225,
  "rkl_teacher": 4.117225,
  "beta": 0.002836
}
```
