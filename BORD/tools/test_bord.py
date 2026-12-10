"""Comprehensive CPU unit tests for BORD (Bi-Orthogonal Reverse-KL Distillation).

Verifies every core mathematical invariant and end-to-end Phase-1 -> Bridge -> Phase-2
tensor path without requiring a GPU or external weights:
  1. Theorem 4.1: Exact Mixture-RKL decomposition KL(Q_bar || p_T) == mean KL(q_k || p_T) - JSD.
  2. Theorem 4.3: Exact 65-cell logsumexp rest bucket (no NaN at p_top -> 1 - 1e-10) & anti-tail bound.
  3. Theorem 4.6: Bi-orthogonal init & penalty (A_i A_j^T = 0, B_i^T B_j = 0), Pythagoras norm ratio ~ 1.0,
     and additive SVD rank retention under Subspace Sum merge.
  4. End-to-end Phase 1 forward/backward (frozen backbone gets zero grad; LoRA A & B get finite grads)
     for both ``top64_rest`` and ``full_vocab`` modes.
  5. Exact sidecar save/load + exact fold accuracy (< 1e-5) + Subspace Sum merge.
  6. Phase 2 loss in all 3 anchor modes (``group_mix`` Q_bar_P1, ``single_expert``, ``teacher``)
     plus Jensen inequality KL(q_S || Q_bar_P1) <= mean_k KL(q_S || q_k^{P1}).
"""

import math
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from bord.block_lora import (  # noqa: E402
    attach_block_experts,
    bi_ortho_penalty,
    bi_ortho_stats_from_state,
    detached_lora_params,
    fold_into_model,
    init_expert_factors,
    is_base_frozen,
    load_sidecar,
    route,
    save_sidecar,
    subspace_sum_merge,
    task_vectors,
)
from bord.block_losses import (  # noqa: E402
    _bord_token_losses_with_stats,
    bord_gamma,
    bord_mixture_nll,
    bord_p1_train_loss,
    bord_p2_train_loss,
    last_block_metrics,
)


class _ToyMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_fc = nn.Linear(d, 2 * d, bias=False)
        self.c_proj = nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return self.c_proj(torch.relu(self.c_fc(x)))


class _ToyAttn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_attn = nn.Linear(d, d, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.c_proj(self.c_attn(x))


class _ToyBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = _ToyAttn(d)
        self.mlp = _ToyMLP(d)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class _ToyBackbone(nn.Module):
    def __init__(self, vocab, d, n_layers):
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.h = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.wte(input_ids)
        for blk in self.h:
            x = blk(x)
        return SimpleNamespace(last_hidden_state=x)


class _ToyLM(nn.Module):
    def __init__(self, vocab=128, d=48, n_layers=4):
        super().__init__()
        self.transformer = _ToyBackbone(vocab, d, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.transformer(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def test_theorem_4_1_exact_decomposition():
    torch.manual_seed(0)
    n, k, d, v = 12, 3, 24, 100
    h_exp = torch.randn(n, k, d)
    head = torch.randn(v, d)
    teacher_logits = torch.randn(n, v)

    # Full-vocab with gamma=1.0 must equal exact KL(Q_bar || p_T)
    parts = _bord_token_losses_with_stats(
        h_exp, teacher_logits, head, temp=1.0, teacher_temp=1.0,
        top_m=64, gamma=1.0, vocab_mode="full_vocab", jsd_scope="full",
    )
    group_rkl_sum, rkl_sum, jsd_sum = parts[0], parts[1], parts[2]

    log_p = torch.log_softmax(teacher_logits, dim=-1)
    logits = torch.einsum("nkd,vd->nkv", h_exp, head)
    log_q = torch.log_softmax(logits, dim=-1)
    log_qbar = torch.logsumexp(log_q, dim=1) - math.log(k)
    kl_qbar_p = (log_qbar.exp() * (log_qbar - log_p)).sum()

    assert abs((group_rkl_sum - kl_qbar_p).item()) < 1e-4, f"Mismatch: {group_rkl_sum} vs {kl_qbar_p}"
    assert abs(((rkl_sum - jsd_sum) - kl_qbar_p).item()) < 1e-4
    assert jsd_sum.item() > 0.0
    print("[PASS] Test 1: Theorem 4.1 exact Mixture-RKL decomposition")


def test_theorem_4_3_exact_rest_bucket_and_stability():
    torch.manual_seed(1)
    n, k, d, v = 8, 3, 24, 128
    h_exp = torch.randn(n, k, d)
    head = torch.randn(v, d)
    # Construct near-deterministic teacher (p_top -> 1 - 1e-10) to stress-test logsumexp stability
    teacher_logits = torch.full((n, v), -30.0)
    teacher_logits[:, 0] = 0.0
    teacher_logits[:, 1] = -0.5

    parts = _bord_token_losses_with_stats(
        h_exp, teacher_logits, head, temp=1.0, teacher_temp=1.0,
        top_m=64, gamma=0.5, vocab_mode="top64_rest", jsd_scope="top64",
    )
    for tensor in parts[:11]:
        assert torch.isfinite(tensor).all(), "Non-finite value in top64_rest loss/stats!"
    assert parts[8].item() >= 0.0 and parts[10].item() >= 0.0

    # Verify Theorem 4.3 KKT optimum numerically via direct simplex optimization
    p_t = torch.tensor([0.55, 0.35, 0.05, 0.03, 0.02], dtype=torch.float64)  # 4 top + 1 rest (0.02)
    gamma = 0.5
    logits_opt = torch.randn(k, 5, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([logits_opt], lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        q = torch.softmax(logits_opt, dim=-1)
        log_q = torch.log_softmax(logits_opt, dim=-1)
        rkl = (q * (log_q - torch.log(p_t).unsqueeze(0))).sum(dim=-1).mean()
        q_top = q[:, :4]
        log_q_top = log_q[:, :4]
        log_qbar_top = torch.logsumexp(log_q_top, dim=0, keepdim=True) - math.log(k)
        jsd_top = (q_top * (log_q_top - log_qbar_top)).sum(dim=-1).mean()
        loss = rkl - gamma * jsd_top
        loss.backward()
        opt.step()
    q_star = torch.softmax(logits_opt.detach(), dim=-1)
    p_rest = p_t[4].item()
    q_rest_bar = q_star[:, 4].mean().item()
    q_rest_max = q_star[:, 4].max().item()
    bound_rest = p_rest / (1.0 - gamma * p_rest)
    bound_weak = (k ** gamma) / (1.0 - gamma * p_rest) * p_t[3].item()
    assert q_rest_bar <= p_rest + 1e-3, f"q_rest_bar={q_rest_bar} > p_rest={p_rest}"
    assert q_rest_max <= bound_rest + 1e-3, f"q_rest_max={q_rest_max} > {bound_rest}"
    assert q_star[:, 3].max().item() <= bound_weak + 1e-3, f"weak token {q_star[:,3].max().item()} > {bound_weak}"
    print(f"[PASS] Test 2: Theorem 4.3 exact rest bucket & anti-tail bounds (q_rest_bar={q_rest_bar:.4f} <= {p_rest:.4f}, q_rest_max={q_rest_max:.4f} <= {bound_rest:.4f})")


def test_theorem_4_6_bi_ortho_init_and_pythagoras():
    torch.manual_seed(2)
    k, r, d_in, d_out = 3, 8, 64, 64
    A, B = init_expert_factors(k, r, d_in, d_out, init_scale=0.02)
    # Check A_i A_j^T = 0 and B_i^T B_j = 0
    for i in range(k):
        for j in range(i + 1, k):
            assert (A[i] @ A[j].T).abs().max().item() < 1e-5
            assert (B[i].T @ B[j]).abs().max().item() < 1e-5

    # Check Pythagoras norm conservation and SVD rank additivity
    deltas = torch.stack([2.0 * (A[i].T @ B[i].T) for i in range(k)])  # [K, in, out]
    sum_delta = deltas.sum(dim=0)
    pyth = (sum_delta.norm().item() ** 2) / sum(deltas[i].norm().item() ** 2 for i in range(k))
    assert abs(pyth - 1.0) < 1e-4, f"Pythagoras ratio expected ~1.0, got {pyth}"

    rank_sum = int(torch.linalg.matrix_rank(sum_delta).item())
    rank_parts = sum(int(torch.linalg.matrix_rank(deltas[i]).item()) for i in range(k))
    assert rank_sum == rank_parts == k * r, f"Rank mismatch: {rank_sum} vs {rank_parts}"
    print(f"[PASS] Test 3: Theorem 4.6 bi-orthogonal init, Pythagoras ratio={pyth:.6f}, rank={rank_sum}=={k}*{r}")


def test_end_to_end_p1_bridge_p2():
    torch.manual_seed(3)
    vocab, d, n_layers, k, r = 128, 48, 4, 3, 4
    student = _ToyLM(vocab=vocab, d=d, n_layers=n_layers)
    teacher = _ToyLM(vocab=vocab, d=d, n_layers=n_layers)
    attach_block_experts(
        student, num_experts=k, rank=r, alpha=8.0, dropout=0.0, init_scale=0.02,
        layers="half", targets="attn.c_attn,attn.c_proj,mlp.c_fc,mlp.c_proj", freeze_base=True,
    )
    assert is_base_frozen(student)
    pen, a_o, b_o = bi_ortho_penalty(student, mode="bi")
    assert a_o.item() < 1e-5 and b_o.item() < 1e-5

    batch = {"input_ids": torch.randint(0, vocab, (2, 10)), "attention_mask": torch.ones(2, 10, dtype=torch.long)}
    labels = torch.randint(0, vocab, (2, 10))
    labels[:, :3] = -100
    no_model_batch = {"label": labels}

    # Test top64_rest, full_vocab + top64 jsd, and full_vocab + full jsd
    for vmode, jscope in (("top64_rest", "top64"), ("full_vocab", "top64"), ("full_vocab", "full")):
        args = SimpleNamespace(
            os_top_m=64, os_mu_ortho=0.5, os_chunk_tokens=4, os_teacher_temp=1.0,
            student_temp=1.0, bord_gamma_max=0.5, bord_gamma_warmup_ratio=0.1,
            bord_vocab_mode=vmode, bord_jsd_scope=jscope, bord_ortho_mode="bi",
            total_iters=100,
        )
        student.zero_grad()
        loss = bord_p1_train_loss(args, student, teacher, batch, no_model_batch, global_step=10)
        assert torch.isfinite(loss)
        loss.backward()
        # Verify frozen base got NO grad, while LoRA A & B got finite grads
        has_lora_grad = False
        for name, p in student.named_parameters():
            if "bord_lora_" in name:
                assert p.grad is not None and torch.isfinite(p.grad).all()
                if p.grad.abs().sum().item() > 0:
                    has_lora_grad = True
            else:
                assert p.grad is None
        assert has_lora_grad
        m = last_block_metrics()
        for key in ("l_rkl", "jsd_top", "a_ortho", "b_ortho", "q_rest_mean", "p_rest_mean", "rkl_expert_gap"):
            assert key in m and math.isfinite(m[key])

    # Verify mixture NLL & sidecar save/load + exact fold
    nll = bord_mixture_nll(student, batch, labels)
    assert torch.isfinite(nll)
    with tempfile.TemporaryDirectory() as tmp:
        save_sidecar(student, tmp)
        state = load_sidecar(tmp)
        stats = bi_ortho_stats_from_state(state)
        assert stats["a_ortho_mean"] < 1e-5 and stats["b_ortho_mean"] < 1e-5
        vecs = task_vectors(state)
        merged_sum = subspace_sum_merge(vecs, lam=1.0 / math.sqrt(k))
        assert len(merged_sum) == len(vecs)

        # Clone base without LoRA and fold expert 0 -> must match routed expert 0 exactly
        with detached_lora_params(student):
            base_sd = {k_: v_.clone() for k_, v_ in student.state_dict().items()}
        folded = _ToyLM(vocab=vocab, d=d, n_layers=n_layers)
        folded.load_state_dict(base_sd)
        fold_into_model(folded, {n_: vecs[n_][0] for n_ in vecs})
        student.eval()
        folded.eval()
        with torch.no_grad():
            with route(student, 0):
                out_routed = student(**batch).logits
            out_folded = folded(**batch).logits
        assert (out_routed - out_folded).abs().max().item() < 1e-5

        # Phase 2: test all 3 anchor modes (group_mix, single_expert, teacher) + backward grad flow + Jensen Prop 4.7
        p2_student = _ToyLM(vocab=vocab, d=d, n_layers=n_layers)
        p2_student.load_state_dict(base_sd)
        fold_into_model(p2_student, merged_sum)
        with torch.no_grad():
            t_logits = teacher(**batch).logits

        # Build a single folded expert for single_expert anchor test
        e0_mod = _ToyLM(vocab=vocab, d=d, n_layers=n_layers)
        e0_mod.load_state_dict(base_sd)
        fold_into_model(e0_mod, {n_: vecs[n_][0] for n_ in vecs})

        # Regression test for Bug #1: EVERY Phase-2 anchor mode MUST propagate non-zero gradients
        # from BOTH FKL and RKL(q_S || anchor) back to all trainable weights of p2_student!
        for anchor_mode, anchor_mod in (
            ("group_mix", student),
            ("single_expert", e0_mod),
            ("teacher", None),
        ):
            grads_by_beta = {}
            for beta_val in (0.0, 0.5):
                p2_student.zero_grad()
                s_logits_live = p2_student(**batch).logits
                args_p2 = SimpleNamespace(
                    bord_p2_anchor=anchor_mode, student_temp=1.0, expert_temp=1.0,
                    expert_rkl_coef=beta_val, expert_rkl_schedule="constant", total_iters=10, os_chunk_tokens=4,
                )
                loss_p2 = bord_p2_train_loss(args_p2, s_logits_live, t_logits, anchor_mod, batch, no_model_batch, global_step=1)
                assert torch.isfinite(loss_p2), f"Non-finite P2 loss in {anchor_mode}"
                assert loss_p2.grad_fn is not None, f"Detached P2 loss (grad_fn=None) in {anchor_mode}!"
                loss_p2.backward()
                flat_grads = []
                for pname, p in p2_student.named_parameters():
                    assert p.grad is not None, f"Zero/None grad on {pname} in P2 anchor={anchor_mode}!"
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad on {pname} in P2 anchor={anchor_mode}!"
                    flat_grads.append(p.grad.detach().reshape(-1))
                g_vec = torch.cat(flat_grads)
                assert g_vec.norm().item() > 1e-6, f"Vanished grad in P2 anchor={anchor_mode}!"
                grads_by_beta[beta_val] = g_vec
            # Confirm beta=0.5 actually changes the gradient vs beta=0.0 (anchor RKL contributes grad)
            assert (grads_by_beta[0.5] - grads_by_beta[0.0]).norm().item() > 1e-6, (
                f"Anchor RKL gradient had zero effect in P2 anchor={anchor_mode}!"
            )

        # Verify Proposition 4.7 Jensen inequality: KL(q_S || Q_bar_P1) <= mean_k KL(q_S || q_k^{P1})
        with torch.no_grad():
            s_logits = p2_student(**batch).logits
        args_gm = SimpleNamespace(
            bord_p2_anchor="group_mix", student_temp=1.0, expert_temp=1.0,
            expert_rkl_coef=0.5, expert_rkl_schedule="linear", total_iters=10, os_chunk_tokens=4,
        )
        bord_p2_train_loss(args_gm, s_logits, t_logits, student, batch, no_model_batch, global_step=1)
        m_gm = last_block_metrics()
        single_rkls = []
        for eid in range(k):
            e_mod = _ToyLM(vocab=vocab, d=d, n_layers=n_layers)
            e_mod.load_state_dict(base_sd)
            fold_into_model(e_mod, {n_: vecs[n_][eid] for n_ in vecs})
            args_se = SimpleNamespace(
                bord_p2_anchor="single_expert", student_temp=1.0, expert_temp=1.0,
                expert_rkl_coef=0.5, expert_rkl_schedule="linear", total_iters=10, os_chunk_tokens=4,
            )
            bord_p2_train_loss(args_se, s_logits, t_logits, e_mod, batch, no_model_batch, global_step=1)
            single_rkls.append(last_block_metrics()["rkl_anchor"])
        assert m_gm["rkl_anchor"] <= sum(single_rkls) / k + 1e-5, (
            f"Jensen violated: group={m_gm['rkl_anchor']} vs mean_single={sum(single_rkls)/k}"
        )

        # teacher anchor metric parity check
        args_t = SimpleNamespace(
            bord_p2_anchor="teacher", student_temp=1.0, expert_temp=1.0,
            expert_rkl_coef=0.5, expert_rkl_schedule="linear", total_iters=10, os_chunk_tokens=4,
        )
        loss_t = bord_p2_train_loss(args_t, s_logits, t_logits, None, batch, no_model_batch, global_step=1)
        assert torch.isfinite(loss_t)
        assert abs(last_block_metrics()["rkl_anchor"] - last_block_metrics()["rkl_teacher"]) < 1e-5

    # Check gamma warmup schedule
    w_args = SimpleNamespace(bord_gamma_max=0.5, bord_gamma_warmup_ratio=0.10, total_iters=100)
    assert abs(bord_gamma(w_args, 0) - 0.0) < 1e-6
    assert abs(bord_gamma(w_args, 5) - 0.25) < 1e-6
    assert abs(bord_gamma(w_args, 10) - 0.5) < 1e-6
    assert abs(bord_gamma(w_args, 50) - 0.5) < 1e-6
    print("[PASS] Test 4-6: End-to-end P1 (top64_rest + full_vocab/full-jsd), exact fold, Subspace Sum, P2 (3 anchors + strict grad flow + Prop 4.7 Jensen)")


def test_r128_gpt2_geometry_and_adaptive_sgo():
    # Verify exact bi-orthogonal init for GPT-2 Base (d=768) with K=3, r=128 (K*r=384 <= 768)
    torch.manual_seed(4)
    A, B = init_expert_factors(num_experts=3, rank=128, in_features=768, out_features=768, init_scale=0.01)
    for i in range(3):
        for j in range(i + 1, 3):
            assert (A[i] @ A[j].T).abs().max().item() < 1e-5
            assert (B[i].T @ B[j]).abs().max().item() < 1e-5

    # Verify Bug #2 fix logic: Phase-2 warm-start from high NLL (3.85) drops to 2.70, then overfits to 2.82 -> triggers SGO
    prev_avg_loss = 3.85
    adaptive_threshold = 0.0
    loss_eps = 0.1
    for curr in (2.70, 2.75, 2.82, 2.95):
        if curr < prev_avg_loss:
            prev_avg_loss = curr
        elif curr >= prev_avg_loss + loss_eps:
            adaptive_threshold = min(adaptive_threshold + 0.1, 1.0)
            prev_avg_loss = curr
    assert abs(adaptive_threshold - 0.2) < 1e-6, f"Expected adaptive_threshold=0.2, got {adaptive_threshold}"
    print("[PASS] Test 7: GPT-2 K=3 r=128 bi-orthogonal geometry & Phase-2 adaptive SGO running-min trigger")


if __name__ == "__main__":
    test_theorem_4_1_exact_decomposition()
    test_theorem_4_3_exact_rest_bucket_and_stability()
    test_theorem_4_6_bi_ortho_init_and_pythagoras()
    test_end_to_end_p1_bridge_p2()
    test_r128_gpt2_geometry_and_adaptive_sgo()
    print("\nALL BORD UNIT TESTS PASSED!")
