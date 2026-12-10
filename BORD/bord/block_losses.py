"""Losses for the two-phase BORD (Bi-Orthogonal Reverse-KL Distillation) pipeline.

Phase 1 (``--type [adaptive-]bord-p1``), K bi-orthogonal LoRA experts on a frozen backbone:

    L_P1 = L_RKL^(65) - gamma(t) * JSD_{V_M}(q_1..q_K) + mu * R_bi-ortho(A, B)

* Default (``--bord-vocab-mode top64_rest``): exact 65-cell partition of the
  vocabulary into the teacher's exact ``top_m=64`` tokens ``V_M`` plus one exact
  residual bucket ``rest = V \\ V_M`` computed in log-space via ``logsumexp``
  (zero NaN, zero catastrophic cancellation, zero heuristic threshold).
  RKL runs over all 65 cells while ``-gamma(t) * JSD`` acts strictly inside
  ``V_M`` with ``gamma < 1``, guaranteeing Theorem 4.3 anti-tail bounds.
* Ablation (``--bord-vocab-mode full_vocab``): full-vocabulary RKL in fp32 with
  ``--bord-jsd-scope {top64, full}`` to test whether ``M=64`` can be dropped.

Phase 2 (``--type [adaptive-]bord-p2``), full-parameter single student initialized
from the best Subspace Sum merge ``W_merged(lam*)``:

    L_P2 = FKL(p_T || q_S) + beta(t) * KL(q_S || anchor)

where ``anchor`` is controlled by ``--bord-p2-anchor``:
* ``group_mix`` (default, 5-line upgrade): frozen Phase-1 group mixture
  ``Q_bar_P1 = (1/K) sum_k q_k^{P1}`` computed via ``logsumexp(log q_k) - log K``.
* ``single_expert`` (ablation A7): single folded best expert ``p_E``.
* ``teacher`` (ablation B1/B2): direct ``RKL(q_S || p_T)`` against raw Teacher.
"""

import math

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from bord.block_lora import (
    bi_ortho_penalty,
    lora_delta_rms,
    repeat_batch,
    route,
    stacked_ids,
    unwrap_model,
)

_METRICS = {}
_LOG_MASK_NEG = -1e9
_LOG_REST_FLOOR = -18.420680743952367  # log(1e-8)


def last_block_metrics():
    return dict(_METRICS)


def _dist_mean(value):
    tensor = value.detach().float().reshape(())
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / dist.get_world_size()
    return tensor


def _store(metrics):
    global _METRICS
    _METRICS = {key: float(_dist_mean(value).item()) for key, value in metrics.items()}


def bord_gamma(args, global_step):
    """Linear warmup for JSD repulsion weight gamma(t): 0 -> gamma_max."""
    gamma_max = float(getattr(args, "bord_gamma_max", 0.5))
    warmup_ratio = float(getattr(args, "bord_gamma_warmup_ratio", 0.10))
    total_iters = int(getattr(args, "total_iters", 0) or 0)
    if warmup_ratio <= 0.0 or total_iters <= 0:
        return gamma_max
    warmup_steps = max(1.0, warmup_ratio * float(total_iters))
    progress = min(1.0, max(0.0, float(global_step) / warmup_steps))
    return gamma_max * progress


def expert_rkl_beta(args, global_step):
    beta = float(getattr(args, "expert_rkl_coef", 0.0))
    if getattr(args, "expert_rkl_schedule", "constant") == "linear" and args.total_iters:
        progress = min(1.0, max(0.0, (global_step - 1) / float(args.total_iters)))
        beta = beta * (1.0 - progress)
    return beta


def _bord_token_losses_with_stats(
    h_exp,
    teacher_logits,
    head,
    temp,
    teacher_temp,
    top_m,
    gamma,
    vocab_mode="top64_rest",
    jsd_scope="top64",
):
    """Exact BORD Phase-1 token losses + theorem diagnostics over one active-token chunk.

    ``h_exp``: ``[n, K, d]`` final hidden states per expert.
    ``teacher_logits``: ``[n, V]``.
    """
    head = head.float()
    teacher = teacher_logits.detach().float()
    num_experts = h_exp.size(1)
    vocab = min(teacher.size(-1), head.size(0))
    if teacher.size(-1) != vocab:
        teacher = teacher[..., :vocab]
    if head.size(0) != vocab:
        head = head[:vocab]
    tau = temp if temp > 0 else 1.0
    t_tau = teacher_temp if teacher_temp > 0 else 1.0

    log_p_full = torch.log_softmax(teacher / t_tau, dim=-1)  # [n, V]
    logits = torch.einsum("nkd,vd->nkv", h_exp.float(), head)  # [n, K, V]
    log_q_full = torch.log_softmax(logits / tau, dim=-1)  # [n, K, V]

    support = max(1, min(int(top_m), vocab))
    if vocab_mode == "full_vocab":
        q_full = log_q_full.exp()
        rkl_per_expert = (q_full * (log_q_full - log_p_full.unsqueeze(1))).sum(dim=-1)  # [n, K]
        if jsd_scope == "full":
            log_q_bar_full = torch.logsumexp(log_q_full, dim=1, keepdim=True) - math.log(num_experts)
            jsd_per_token = (q_full * (log_q_full - log_q_bar_full)).sum(dim=-1).mean(dim=-1)  # [n]
        else:
            _, top_idx = torch.topk(log_p_full, k=support, dim=-1)
            top_idx_k = top_idx.unsqueeze(1).expand(-1, num_experts, -1)
            log_q_top = log_q_full.gather(-1, top_idx_k)
            q_top = log_q_top.exp()
            log_q_bar_top = torch.logsumexp(log_q_top, dim=1, keepdim=True) - math.log(num_experts)
            jsd_per_token = (q_top * (log_q_top - log_q_bar_top)).sum(dim=-1).mean(dim=-1)  # [n]

        # Rest-bucket diagnostics only (no autograd needed in full_vocab mode -> saves memory & backward time)
        with torch.no_grad():
            if support < vocab:
                _, top_idx_diag = torch.topk(log_p_full, k=support, dim=-1)
                mask_top = torch.zeros_like(log_p_full, dtype=torch.bool)
                mask_top.scatter_(1, top_idx_diag, True)
                p_rest = torch.logsumexp(log_p_full.masked_fill(mask_top, _LOG_MASK_NEG), dim=-1).exp()
                q_rest = torch.logsumexp(log_q_full.masked_fill(mask_top.unsqueeze(1), _LOG_MASK_NEG), dim=-1).exp()
            else:
                p_rest = log_p_full.new_full((log_p_full.size(0),), math.exp(_LOG_REST_FLOOR))
                q_rest = log_q_full.new_full((log_q_full.size(0), num_experts), math.exp(_LOG_REST_FLOOR))
    elif vocab_mode == "top64_rest":
        top_log_p, top_idx = torch.topk(log_p_full, k=support, dim=-1)  # [n, M]
        top_idx_k = top_idx.unsqueeze(1).expand(-1, num_experts, -1)  # [n, K, M]
        log_q_top = log_q_full.gather(-1, top_idx_k)  # [n, K, M]
        q_top = log_q_top.exp()  # [n, K, M]

        # Exact rest bucket in log-space via logsumexp on complement V \ V_M
        if support < vocab:
            mask_top = torch.zeros_like(log_p_full, dtype=torch.bool)
            mask_top.scatter_(1, top_idx, True)
            log_p_rest = torch.logsumexp(log_p_full.masked_fill(mask_top, _LOG_MASK_NEG), dim=-1)  # [n]
            log_q_rest = torch.logsumexp(log_q_full.masked_fill(mask_top.unsqueeze(1), _LOG_MASK_NEG), dim=-1)  # [n, K]
            p_rest = log_p_rest.exp()
            q_rest = log_q_rest.exp()
        else:
            log_p_rest = log_p_full.new_full((log_p_full.size(0),), _LOG_REST_FLOOR)
            log_q_rest = log_q_full.new_full((log_q_full.size(0), num_experts), _LOG_REST_FLOOR)
            p_rest = log_p_rest.exp()
            q_rest = log_q_rest.exp()

        rkl_top = (q_top * (log_q_top - top_log_p.unsqueeze(1))).sum(dim=-1)  # [n, K]
        if support < vocab:
            rkl_rest = q_rest * (log_q_rest - log_p_rest.unsqueeze(1).clamp_min(_LOG_REST_FLOOR))  # [n, K]
            rkl_per_expert = rkl_top + rkl_rest
        else:
            rkl_per_expert = rkl_top
        # JSD acts STRICTLY inside V_M (never pushes mass into rest bucket)
        log_q_bar_top = torch.logsumexp(log_q_top, dim=1, keepdim=True) - math.log(num_experts)
        jsd_per_token = (q_top * (log_q_top - log_q_bar_top)).sum(dim=-1).mean(dim=-1)  # [n]
    elif vocab_mode == "top64_only":
        top_log_p, top_idx = torch.topk(log_p_full, k=support, dim=-1)  # [n, M]
        top_idx_k = top_idx.unsqueeze(1).expand(-1, num_experts, -1)  # [n, K, M]
        log_q_top = log_q_full.gather(-1, top_idx_k)  # [n, K, M]
        with torch.no_grad():
            if support < vocab:
                mask_top = torch.zeros_like(log_p_full, dtype=torch.bool)
                mask_top.scatter_(1, top_idx, True)
                p_rest = torch.logsumexp(log_p_full.masked_fill(mask_top, _LOG_MASK_NEG), dim=-1).exp()
                q_rest = torch.logsumexp(log_q_full.masked_fill(mask_top.unsqueeze(1), _LOG_MASK_NEG), dim=-1).exp()
            else:
                p_rest = log_p_full.new_full((log_p_full.size(0),), math.exp(_LOG_REST_FLOOR))
                q_rest = log_q_full.new_full((log_q_full.size(0), num_experts), math.exp(_LOG_REST_FLOOR))
        # Ablation A2: local softmax over top-64 only (no rest bucket)
        log_p_norm = torch.log_softmax(top_log_p, dim=-1)
        log_q_norm = torch.log_softmax(log_q_top, dim=-1)
        q_norm = log_q_norm.exp()
        rkl_per_expert = (q_norm * (log_q_norm - log_p_norm.unsqueeze(1))).sum(dim=-1)
        log_q_bar_norm = torch.logsumexp(log_q_norm, dim=1, keepdim=True) - math.log(num_experts)
        jsd_per_token = (q_norm * (log_q_norm - log_q_bar_norm)).sum(dim=-1).mean(dim=-1)
    else:
        raise ValueError(f"Unknown --bord-vocab-mode: {vocab_mode}")

    rkl_sum = rkl_per_expert.mean(dim=-1).sum()
    jsd_sum = jsd_per_token.sum()
    group_rkl_sum = rkl_sum - float(gamma) * jsd_sum

    with torch.no_grad():
        q_full_ng = log_q_full.exp()
        p_full_ng = log_p_full.exp()
        log_mix_full = torch.logsumexp(log_q_full, dim=1) - math.log(num_experts)
        ent_expert = -(q_full_ng * log_q_full).sum(dim=-1)  # [n, K]
        ent_mix = -(log_mix_full.exp() * log_mix_full).sum(dim=-1)  # [n]
        ent_teacher = -(p_full_ng * log_p_full).sum(dim=-1)  # [n]
        gain_sum = (ent_mix - ent_expert.mean(dim=-1)).sum()
        student_ent_sum = ent_expert.mean(dim=-1).sum()
        teacher_ent_sum = ent_teacher.sum()
        logit_std_s_sum = logits.std(dim=-1).mean(dim=-1).sum()
        logit_std_t_sum = teacher.std(dim=-1).sum()
        q_rest_mean_sum = q_rest.mean(dim=-1).sum()
        q_rest_max_sum = q_rest.max(dim=-1).values.sum()
        p_rest_sum = p_rest.sum()
        rkl_per_expert_sum = rkl_per_expert.sum(dim=0)  # [K]

    return (
        group_rkl_sum,
        rkl_sum,
        jsd_sum,
        gain_sum,
        student_ent_sum,
        teacher_ent_sum,
        logit_std_s_sum,
        logit_std_t_sum,
        q_rest_mean_sum,
        q_rest_max_sum,
        p_rest_sum,
        rkl_per_expert_sum,
    )


def _backbone(core):
    if hasattr(core, "transformer"):
        return core.transformer
    if hasattr(core, "model"):
        return core.model
    raise RuntimeError("Unsupported model architecture: expected .transformer (GPT-2) or .model (Qwen2/Llama).")


def _expert_hidden(core, batch, num_experts):
    """Final hidden states ``[K, B, L, d]`` for every expert on ``batch``."""
    batch_size = batch["input_ids"].size(0)
    rep = repeat_batch(batch, num_experts)
    ids = stacked_ids(num_experts, batch_size, batch["input_ids"].device)
    backbone = _backbone(core)
    gc_modules = [m for m in backbone.modules() if getattr(m, "gradient_checkpointing", False)]
    for m in gc_modules:
        m.gradient_checkpointing = False
    try:
        with route(core, ids):
            out = backbone(**rep, use_cache=False)
    finally:
        for m in gc_modules:
            m.gradient_checkpointing = True
    hidden = out.last_hidden_state
    return hidden.view(num_experts, batch_size, *hidden.shape[1:])


def bord_p1_train_loss(args, model, teacher_model, model_batch, no_model_batch, global_step=1):
    """BORD Phase 1 loss: ``L_RKL^(65) - gamma(t) * JSD_{V_M} + mu * R_bi-ortho(A, B)``."""
    core = unwrap_model(model)
    num_experts = core.bord_router.num_experts
    with torch.no_grad():
        teacher_model.eval()
        teacher_logits = teacher_model(**model_batch, use_cache=False).logits

    hidden = _expert_hidden(core, model_batch, num_experts)
    labels = no_model_batch["label"]
    length = min(hidden.size(2), teacher_logits.size(1), labels.size(1))
    mask = labels[:, :length] != -100
    h_exp = hidden[:, :, :length][:, mask].transpose(0, 1)  # [n, K, d]
    teacher = teacher_logits[:, :length][mask]  # [n, V]
    head = core.lm_head.weight
    num_tokens = h_exp.size(0)

    gamma = bord_gamma(args, global_step)
    vocab_mode = getattr(args, "bord_vocab_mode", "top64_rest")
    jsd_scope = getattr(args, "bord_jsd_scope", "top64")

    zero = h_exp.float().sum() * 0.0
    sums = [zero] * 11 + [h_exp.new_zeros((num_experts,), dtype=torch.float32)]
    if num_tokens > 0:
        chunk = max(1, int(getattr(args, "os_chunk_tokens", 32)))
        use_ckpt = torch.is_grad_enabled()
        temp = float(getattr(args, "student_temp", 1.0))
        t_temp = float(getattr(args, "os_teacher_temp", 1.0))
        top_m = int(getattr(args, "os_top_m", 64))

        def _run(he, te, w):
            return _bord_token_losses_with_stats(
                he, te, w, temp, t_temp, top_m, gamma, vocab_mode, jsd_scope,
            )

        for start in range(0, num_tokens, chunk):
            end = min(num_tokens, start + chunk)
            he = h_exp[start:end]
            te = teacher[start:end]
            if use_ckpt and end - start < num_tokens:
                parts = checkpoint(_run, he, te, head, use_reentrant=False)
            else:
                parts = _run(he, te, head)
            sums = [a + b for a, b in zip(sums, parts)]

    denom = float(max(1, num_tokens))
    l_group_rkl = sums[0] / denom
    l_rkl = sums[1] / denom
    jsd_top = sums[2] / denom

    ortho_mode = getattr(args, "bord_ortho_mode", "bi")
    r_bi_ortho, a_ortho, b_ortho = bi_ortho_penalty(core, mode=ortho_mode)
    mu = float(getattr(args, "os_mu_ortho", 0.02))
    loss = l_group_rkl + mu * r_bi_ortho

    rkl_per_k = sums[11] / denom
    rkl_min = rkl_per_k.min()
    rkl_max = rkl_per_k.max()
    q_rest_mean = sums[8] / denom
    q_rest_max = sums[9] / denom
    p_rest_mean = sums[10] / denom

    _store({
        "l_group_rkl": l_group_rkl,
        "l_rkl": l_rkl,
        "jsd_top": jsd_top,
        "gamma": l_rkl.new_tensor(gamma),
        "r_bi_ortho": r_bi_ortho,
        "a_ortho": a_ortho,
        "b_ortho": b_ortho,
        "q_rest_mean": q_rest_mean,
        "q_rest_max": q_rest_max,
        "p_rest_mean": p_rest_mean,
        "rkl_expert_min": rkl_min,
        "rkl_expert_max": rkl_max,
        "rkl_expert_gap": rkl_max - rkl_min,
        "entropy_gain": sums[3] / denom,
        "student_entropy": sums[4] / denom,
        "teacher_entropy": sums[5] / denom,
        "logit_std_student": sums[6] / denom,
        "logit_std_teacher": sums[7] / denom,
        "lora_delta_rms": lora_delta_rms(core).to(device=l_rkl.device),
    })
    return loss


def bord_mixture_nll(model, batch, labels, chunk_tokens=64):
    """Token-mean NLL of the uniform expert mixture (T = 1) on ``labels``."""
    core = unwrap_model(model)
    num_experts = core.bord_router.num_experts
    hidden = _expert_hidden(core, batch, num_experts)
    length = min(hidden.size(2), labels.size(1))
    mask = labels[:, :length] != -100
    h = hidden[:, :, :length][:, mask].transpose(0, 1)
    target = labels[:, :length][mask]
    head = core.lm_head.weight
    if h.size(0) == 0:
        return h.float().sum() * 0.0

    def _nll(hc, tc, w):
        logits = torch.einsum("nkd,vd->nkv", hc.float(), w.float())
        log_p = torch.log_softmax(logits, dim=-1)
        picked = log_p.gather(-1, tc.view(-1, 1, 1).expand(-1, log_p.size(1), 1)).squeeze(-1)
        return -(torch.logsumexp(picked, dim=1) - math.log(log_p.size(1))).sum()

    total = h.float().sum() * 0.0
    use_ckpt = torch.is_grad_enabled()
    for start in range(0, h.size(0), chunk_tokens):
        end = min(h.size(0), start + chunk_tokens)
        if use_ckpt and end - start < h.size(0):
            total = total + checkpoint(_nll, h[start:end], target[start:end], head, use_reentrant=False)
        else:
            total = total + _nll(h[start:end], target[start:end], head)
    return total / h.size(0)


def bord_p2_train_loss(args, student_logits, teacher_logits, expert_model, model_batch, no_model_batch, global_step):
    """BORD Phase 2 loss: ``FKL(p_T || q_S) + beta(t) * KL(q_S || anchor)``.

    ``--bord-p2-anchor`` selects the RKL anchor:
      - ``group_mix`` (default): frozen Phase-1 group mixture ``Q_bar_P1 = (1/K) sum_k q_k^{P1}``
        computed chunk-by-chunk in fp32 via ``logsumexp(log q_k) - log K``.
      - ``single_expert`` (ablation A7): single folded Phase-1 expert ``p_E``.
      - ``teacher`` (ablation B1/B2): direct ``RKL(q_S || p_T)`` against raw Teacher.
    """
    labels = no_model_batch["label"]
    anchor_mode = getattr(args, "bord_p2_anchor", "group_mix")
    tau = float(getattr(args, "student_temp", 1.0)) or 1.0
    e_tau = float(getattr(args, "expert_temp", 1.0)) or 1.0
    beta = expert_rkl_beta(args, global_step)

    length = min(student_logits.size(1), teacher_logits.size(1), labels.size(1))
    mask = labels[:, :length] != -100
    vocab = min(student_logits.size(-1), teacher_logits.size(-1))

    # Extract active tokens for student and teacher
    student = student_logits[:, :length, :vocab][mask].float()  # [n, V]
    teacher = teacher_logits[:, :length, :vocab][mask].float()  # [n, V]
    num_tokens = max(1, student.size(0))

    # Precompute anchor hidden states or logits under no_grad.
    # CRITICAL: NEVER slice/reassign `student` inside `torch.no_grad()` — slicing a non-leaf
    # tensor inside `no_grad()` strips `grad_fn` silently (`requires_grad` stays True, grad=None)!
    anchor_hidden = None
    anchor_head = None
    anchor_logits = None
    eff_len = length
    if anchor_mode == "group_mix":
        if expert_model is None:
            raise ValueError("--bord-p2-anchor group_mix requires --expert-model-path (Phase-1 checkpoint with bord_lora.pt)")
        core_e = unwrap_model(expert_model)
        if getattr(core_e, "bord_router", None) is None:
            raise ValueError("--bord-p2-anchor group_mix expected BORD LoRA experts attached to expert_model")
        with torch.no_grad():
            expert_model.eval()
            h_e = _expert_hidden(core_e, model_batch, core_e.bord_router.num_experts)  # [K, B, L_e, d]
            eff_len = min(length, h_e.size(2))
            anchor_mask = labels[:, :eff_len] != -100
            anchor_hidden = h_e[:, :, :eff_len][:, anchor_mask].transpose(0, 1).detach()  # [n, K, d]
            anchor_head = core_e.lm_head.weight[:vocab].detach().float()
            vocab = min(vocab, anchor_head.size(0))
            anchor_head = anchor_head[:vocab]
        # Perform all student/teacher slicing OUTSIDE torch.no_grad() to preserve autograd!
        if eff_len != length:
            mask = labels[:, :eff_len] != -100
            student = student_logits[:, :eff_len, :vocab][mask].float()
            teacher = teacher_logits[:, :eff_len, :vocab][mask].float()
        elif student.size(-1) != vocab:
            student = student[..., :vocab]
            teacher = teacher[..., :vocab]
        num_tokens = max(1, student.size(0))
    elif anchor_mode == "single_expert":
        if expert_model is None:
            raise ValueError("--bord-p2-anchor single_expert requires --expert-model-path")
        with torch.no_grad():
            expert_model.eval()
            e_out = expert_model(**model_batch, use_cache=False).logits
            eff_len = min(length, e_out.size(1))
            anchor_mask = labels[:, :eff_len] != -100
            vocab = min(vocab, e_out.size(-1))
            anchor_logits = e_out[:, :eff_len, :vocab][anchor_mask].detach().float()
        # Perform all student/teacher slicing OUTSIDE torch.no_grad() to preserve autograd!
        if eff_len != length:
            mask = labels[:, :eff_len] != -100
            student = student_logits[:, :eff_len, :vocab][mask].float()
            teacher = teacher_logits[:, :eff_len, :vocab][mask].float()
        elif student.size(-1) != vocab:
            student = student[..., :vocab]
            teacher = teacher[..., :vocab]
        num_tokens = max(1, student.size(0))
    elif anchor_mode == "teacher":
        pass
    else:
        raise ValueError(f"Unknown --bord-p2-anchor: {anchor_mode}")

    # Chunked computation so group_mix [chunk, K, V] stays memory-light on Qwen 151k vocab
    chunk = max(1, int(getattr(args, "os_chunk_tokens", 32)))
    fkl_sum = student.sum() * 0.0
    rkl_sum = student.sum() * 0.0
    rkl_t_sum = student.sum() * 0.0
    ent_s_sum = student.sum() * 0.0
    ent_t_sum = student.sum() * 0.0
    std_s_sum = student.sum() * 0.0
    std_t_sum = student.sum() * 0.0

    for start in range(0, student.size(0), chunk):
        end = min(student.size(0), start + chunk)
        sc = student[start:end]
        tc = teacher[start:end]
        log_q = torch.log_softmax(sc / tau, dim=-1)
        q = log_q.exp()
        log_p_t = torch.log_softmax(tc, dim=-1)
        p_t = log_p_t.exp()

        inf_s = torch.isinf(sc)
        inf_t = torch.isinf(tc)
        fkl_sum = fkl_sum - torch.masked_fill(p_t * log_q, inf_s | inf_t, 0.0).sum()

        if anchor_mode == "group_mix":
            with torch.no_grad():
                hc = anchor_hidden[start:end].float()  # [c, K, d]
                e_logits = torch.einsum("nkd,vd->nkv", hc, anchor_head)  # [c, K, V]
                log_q_k = torch.log_softmax(e_logits / e_tau, dim=-1)
                log_anchor = torch.logsumexp(log_q_k, dim=1) - math.log(hc.size(1))  # [c, V]
            rkl_sum = rkl_sum + torch.masked_fill(q * (log_q - log_anchor), inf_s, 0.0).sum()
        elif anchor_mode == "single_expert":
            ec = anchor_logits[start:end]
            log_anchor = torch.log_softmax(ec / e_tau, dim=-1)
            rkl_sum = rkl_sum + torch.masked_fill(q * (log_q - log_anchor), inf_s | torch.isinf(ec), 0.0).sum()
        else:  # teacher
            rkl_sum = rkl_sum + torch.masked_fill(q * (log_q - log_p_t), inf_s | inf_t, 0.0).sum()

        with torch.no_grad():
            rkl_t_sum = rkl_t_sum + torch.masked_fill(q * (log_q - log_p_t), inf_s | inf_t, 0.0).sum()
            ent_s_sum = ent_s_sum - torch.masked_fill(q * log_q, inf_s, 0.0).sum()
            ent_t_sum = ent_t_sum - torch.masked_fill(p_t * log_p_t, inf_t, 0.0).sum()
            std_s_sum = std_s_sum + sc.std(dim=-1).sum()
            std_t_sum = std_t_sum + tc.std(dim=-1).sum()

    denom = float(num_tokens)
    fkl = fkl_sum / denom
    rkl = rkl_sum / denom
    loss = fkl + beta * rkl

    _store({
        "fkl_teacher": fkl,
        "rkl_anchor": rkl,
        "rkl_teacher": rkl_t_sum / denom,
        "beta": fkl.new_tensor(beta),
        "student_entropy": ent_s_sum / denom,
        "teacher_entropy": ent_t_sum / denom,
        "logit_std_student": std_s_sum / denom,
        "logit_std_teacher": std_t_sum / denom,
    })
    return loss
