"""Multi-expert Bi-Orthogonal LoRA for BORD (Phase 1 & Frozen Group-TA in Phase 2).

K low-rank experts sit on the chosen Attention + MLP linear projections of the
upper Transformer blocks (default: ``half``). Expert ``k`` computes

    y = x W + b + s * (dropout(x) A_k^T) B_k^T,      s = alpha / r

Both ``A`` and ``B`` are initialized bi-orthogonally across experts:
``A_i A_j^T = 0`` and ``B_i^T B_j = 0`` for ``i != j``, with small non-zero
``B`` gain (``init_scale``) to immediately break the symmetric saddle point of
``-gamma * JSD`` at step 0.

Because experts are bi-orthogonal, they merge cleanly by Scaled Subspace Sum:

    W_merged(lam) = W_0 + lam * sum_k s * A_k^T B_k^T

with Pythagorean norm conservation and additive SVD rank (Theorem 4.6).
"""

import math
import os
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

SIDECAR_NAME = "bord_lora.pt"
LEGACY_SIDECAR_NAME = "os_block_lora.pt"
DEFAULT_LAYERS = "half"
DEFAULT_TARGETS = "attn.c_attn,attn.c_proj,mlp.c_fc,mlp.c_proj"


def unwrap_model(model):
    seen = set()
    while hasattr(model, "module") and model.module is not model and id(model) not in seen:
        seen.add(id(model))
        model = model.module
    return model


class ExpertRouter:
    """Shared routing state for every hooked module."""

    def __init__(self, num_experts, rank, alpha, dropout):
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.dropout = float(dropout)
        self.ids = None


def _blocks_and_prefix(model):
    model = unwrap_model(model)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h, "transformer.h"
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, "model.layers"
    raise RuntimeError(
        "BORD block LoRA expects a GPT-2 (transformer.h) or Llama/Qwen2 (model.layers) style model."
    )


def _blocks(model):
    blocks, _ = _blocks_and_prefix(model)
    return blocks


def resolve_layers(spec, num_layers):
    """Resolve layer spec to sorted block indices: all, half, lastN, or comma list."""
    spec = str(spec).strip().lower()
    if spec == "all":
        return list(range(num_layers))
    if spec == "half":
        return list(range(num_layers // 2, num_layers))
    if spec.startswith("last"):
        count = int(spec[4:])
        if count <= 0 or count > num_layers:
            raise ValueError(f"cannot take the last {count} of {num_layers} blocks")
        return list(range(num_layers - count, num_layers))
    layers = sorted({int(x) for x in spec.split(",") if x.strip()})
    for layer in layers:
        if layer < 0 or layer >= num_layers:
            raise ValueError(f"block {layer} is outside 0..{num_layers - 1}")
    return layers


def target_names(model, layers, targets):
    _, prefix = _blocks_and_prefix(model)
    names = []
    for layer in layers:
        for target in str(targets).split(","):
            target = target.strip()
            if target:
                names.append(f"{prefix}.{layer}.{target}")
    return names


def _get_module(model, name):
    module = unwrap_model(model)
    for part in name.split("."):
        module = getattr(module, part)
    return module


def _conv_shape(module):
    weight = getattr(module, "weight", None)
    if weight is None or weight.dim() != 2:
        raise RuntimeError(f"{module.__class__.__name__} has no 2-D weight")
    # GPT-2 Conv1D stores [in, out]; nn.Linear stores [out, in].
    if module.__class__.__name__ == "Conv1D":
        return int(weight.shape[0]), int(weight.shape[1]), True
    return int(weight.shape[1]), int(weight.shape[0]), False


def init_expert_factors(num_experts, rank, in_features, out_features, init_scale):
    """Bi-orthogonal initialization of ``A`` and ``B`` across experts.

    ``A_cat = [A_1; ...; A_K]`` (``[K r, in]``) is drawn with ``orthogonal_(gain=1.0)``
    so ``A_i A_j^T = 0`` for ``i != j`` (when ``K r <= in``).
    ``B_cat = [B_1 ... B_K]`` (``[out, K r]``) is drawn with ``orthogonal_(gain=init_scale)``
    so ``B_i^T B_j = 0`` for ``i != j`` and symmetry is broken at step 0.
    """
    a_cat = torch.empty(num_experts * rank, in_features, dtype=torch.float32)
    nn.init.orthogonal_(a_cat, gain=1.0)
    lora_A = a_cat.view(num_experts, rank, in_features).contiguous()

    b_cat = torch.empty(out_features, num_experts * rank, dtype=torch.float32)
    nn.init.orthogonal_(b_cat, gain=float(init_scale))
    lora_B = b_cat.view(out_features, num_experts, rank).permute(1, 0, 2).contiguous()
    return lora_A, lora_B


def expert_delta(x, lora_A, lora_B, ids, scale, dropout, training):
    """Low-rank shift for ``x`` (``[rows, ..., in]``) under routing ``ids``."""
    dtype = x.dtype
    x_in = F.dropout(x, p=dropout, training=training) if dropout > 0 else x
    if isinstance(ids, int):
        a = F.linear(x_in, lora_A[ids].to(dtype))
        return scale * F.linear(a, lora_B[ids].to(dtype))
    ids = ids.to(device=x.device, dtype=torch.long).view(-1)
    if ids.numel() != x.size(0):
        raise RuntimeError(f"router has {ids.numel()} expert ids for a batch of {x.size(0)} rows")
    a_rows = lora_A.to(dtype)[ids]
    b_rows = lora_B.to(dtype)[ids]
    flat = x_in.reshape(x.size(0), -1, x.size(-1))
    a = torch.einsum("bti,bri->btr", flat, a_rows)
    delta = torch.einsum("btr,bor->bto", a, b_rows)
    return scale * delta.reshape(*x.shape[:-1], delta.size(-1))


def _make_hook(router):
    def hook(module, inputs, output):
        ids = router.ids
        if ids is None:
            return output
        delta = expert_delta(
            inputs[0], module.bord_lora_A, module.bord_lora_B, ids,
            router.scale, router.dropout, module.training,
        )
        return output + delta.to(output.dtype)
    return hook


def attach_block_experts(model, num_experts, rank, alpha, dropout=0.05, init_scale=0.02,
                         layers=DEFAULT_LAYERS, targets=DEFAULT_TARGETS, state=None, freeze_base=False):
    """Register K bi-orthogonal LoRA experts on target modules and hook them."""
    core = unwrap_model(model)
    if getattr(core, "bord_router", None) is not None:
        return core
    if state is not None:
        cfg = state["config"]
        num_experts, rank, alpha = cfg["num_experts"], cfg["rank"], cfg["alpha"]
        dropout = cfg.get("dropout", dropout)
        names = list(state["modules"].keys())
        layer_list = cfg.get("layers")
        targets = cfg.get("targets", targets)
    else:
        layer_list = resolve_layers(layers, len(_blocks(core)))
        names = target_names(core, layer_list, targets)

    if freeze_base:
        for param in core.parameters():
            param.requires_grad_(False)
        if hasattr(core, "enable_input_require_grads"):
            try:
                core.enable_input_require_grads()
            except Exception:
                pass

    router = ExpertRouter(num_experts, rank, alpha, dropout)
    ref = next(core.parameters())
    for name in names:
        module = _get_module(core, name)
        in_f, out_f, _ = _conv_shape(module)
        if state is not None:
            lora_A = state["modules"][name]["A"].float()
            lora_B = state["modules"][name]["B"].float()
        else:
            lora_A, lora_B = init_expert_factors(num_experts, rank, in_f, out_f, init_scale)
        p_a = nn.Parameter(lora_A.to(device=ref.device, dtype=ref.dtype), requires_grad=True)
        p_b = nn.Parameter(lora_B.to(device=ref.device, dtype=ref.dtype), requires_grad=True)
        module.register_parameter("bord_lora_A", p_a)
        module.register_parameter("bord_lora_B", p_b)
        module._bord_hook_handle = module.register_forward_hook(_make_hook(router))

    core.bord_router = router
    core.bord_names = names
    core.bord_config = {
        "num_experts": int(num_experts),
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "init_scale": float(init_scale),
        "layers": layer_list,
        "targets": str(targets),
        "freeze_base": bool(freeze_base),
    }
    return core


def is_base_frozen(model):
    """Return True if all non-LoRA parameters of ``model`` have ``requires_grad == False``."""
    core = unwrap_model(model)
    has_base = False
    for name, param in core.named_parameters():
        if "bord_lora_" in name:
            continue
        has_base = True
        if param.requires_grad:
            return False
    return has_base


def lora_modules(model):
    core = unwrap_model(model)
    return [(name, _get_module(core, name)) for name in getattr(core, "bord_names", [])]


def lora_parameter_count(model):
    return sum(m.bord_lora_A.numel() + m.bord_lora_B.numel() for _, m in lora_modules(model))


def lora_delta_rms(model):
    """Exact RMS of ``s * B_k @ A_k`` across all experts and hooked modules in O(K r^2 (in + out))."""
    core = unwrap_model(model)
    router = getattr(core, "bord_router", None)
    if router is None:
        return torch.tensor(0.0)
    scale_sq = float(router.scale) ** 2
    sq_sum = None
    total_elems = 0
    with torch.no_grad():
        for _, module in lora_modules(core):
            a = module.bord_lora_A.float()  # [K, r, in]
            b = module.bord_lora_B.float()  # [K, out, r]
            aa = torch.einsum("kri,ksi->krs", a, a)
            bb = torch.einsum("kor,kos->krs", b, b)
            mod_sq = scale_sq * (aa * bb).sum()
            sq_sum = mod_sq if sq_sum is None else sq_sum + mod_sq
            total_elems += int(a.size(0) * a.size(2) * b.size(1))
    if sq_sum is None or total_elems == 0:
        return torch.tensor(0.0)
    return torch.sqrt((sq_sum / float(total_elems)).clamp_min(0.0))


@contextmanager
def route(model, ids):
    """Run the model with expert routing ``ids`` (None, int or LongTensor)."""
    core = unwrap_model(model)
    router = getattr(core, "bord_router", None)
    if router is None:
        yield core
        return
    previous = router.ids
    router.ids = ids
    try:
        yield core
    finally:
        router.ids = previous


def stacked_ids(num_experts, batch, device):
    """Expert ids for a batch repeated K times, expert-major: [0]*B + [1]*B + ..."""
    return torch.arange(num_experts, device=device).repeat_interleave(batch)


def repeat_batch(batch, times):
    return {key: value.repeat(times, *([1] * (value.dim() - 1))) for key, value in batch.items()}


@contextmanager
def detached_lora_params(model):
    """Temporarily remove the LoRA tensors so ``save_pretrained`` writes a plain CausalLM."""
    core = unwrap_model(model)
    held = []
    for _, module in lora_modules(core):
        held.append((module, module._parameters.pop("bord_lora_A"), module._parameters.pop("bord_lora_B")))
    try:
        yield core
    finally:
        for module, lora_A, lora_B in held:
            module.register_parameter("bord_lora_A", lora_A)
            module.register_parameter("bord_lora_B", lora_B)


def save_sidecar(model, save_dir):
    core = unwrap_model(model)
    if getattr(core, "bord_router", None) is None:
        return None
    os.makedirs(save_dir, exist_ok=True)
    blob = {
        "config": dict(core.bord_config),
        "modules": {
            name: {
                "A": module.bord_lora_A.detach().float().cpu(),
                "B": module.bord_lora_B.detach().float().cpu(),
            }
            for name, module in lora_modules(core)
        },
    }
    path = os.path.join(save_dir, SIDECAR_NAME)
    torch.save(blob, path)
    return path


def sidecar_path(model_dir):
    for fname in (SIDECAR_NAME, LEGACY_SIDECAR_NAME):
        cand = os.path.join(model_dir, fname)
        if os.path.exists(cand):
            return cand
    return None


def load_sidecar(model_dir):
    path = sidecar_path(model_dir)
    if path is None:
        raise FileNotFoundError(f"No {SIDECAR_NAME} found in {model_dir} (not a BORD Phase-1 checkpoint)")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def bi_ortho_penalty(model, mode="bi"):
    """Bi-orthogonal subspace penalty ``R_bi-ortho(A, B)`` (Eq. 7 of proposal_bord.tex).

    For each hooked module and each pair ``i < j``:
      a_term = || normalize(A_i) normalize(A_j)^T ||_F^2 / r^2
      b_term = || normalize(B_i)^T normalize(B_j) ||_F^2 / r^2

    Averaged over ``C(K, 2)`` pairs and over all hooked modules ``|M|`` so each
    term lives strictly in ``[0, 1]`` independent of rank ``r`` and ``K``.

    Returns ``(total_penalty, a_ortho_mean, b_ortho_mean)``.
    """
    mods = lora_modules(model)
    if not mods:
        zero = torch.tensor(0.0)
        return zero, zero, zero
    ref_param = mods[0][1].bord_lora_A
    zero = ref_param.float().sum() * 0.0
    if mode == "none":
        return zero, zero, zero

    a_total = zero
    b_total = zero
    for _, module in mods:
        lora_A = module.bord_lora_A  # [K, r, in]
        lora_B = module.bord_lora_B  # [K, out, r]
        k = lora_A.size(0)
        r = lora_A.size(1)
        if k < 2:
            continue
        num_pairs = float(k * (k - 1) // 2)
        denom = num_pairs * float(r * r)
        pairs = torch.triu_indices(k, k, offset=1, device=lora_A.device)

        # B-ortho: normalize columns along out-dim (dim=1)
        b_norm = F.normalize(lora_B.float(), p=2, dim=1, eps=1e-12)
        b_gram = torch.einsum("ior,jos->ijrs", b_norm, b_norm)
        b_val = (b_gram[pairs[0], pairs[1]] ** 2).sum() / denom
        b_total = b_total + b_val

        # A-ortho: normalize rows along in-dim (dim=2)
        a_norm = F.normalize(lora_A.float(), p=2, dim=2, eps=1e-12)
        a_gram = torch.einsum("kri,jsi->kjrs", a_norm, a_norm)
        a_val = (a_gram[pairs[0], pairs[1]] ** 2).sum() / denom
        a_total = a_total + a_val

    n_mods = float(len(mods))
    a_mean = a_total / n_mods
    b_mean = b_total / n_mods
    if mode == "b_only":
        return b_mean, a_mean.detach(), b_mean
    return a_mean + b_mean, a_mean, b_mean


def bi_ortho_stats_from_state(state):
    """Compute exact A-ortho and B-ortho diagnostics directly from a saved sidecar dict."""
    mods = state["modules"]
    a_vals, b_vals = [], []
    for _, tensors in mods.items():
        lora_A = tensors["A"].float()
        lora_B = tensors["B"].float()
        k, r = lora_A.size(0), lora_A.size(1)
        if k < 2:
            continue
        pairs = torch.triu_indices(k, k, offset=1)
        denom = float((k * (k - 1) // 2) * r * r)
        a_norm = F.normalize(lora_A, p=2, dim=2, eps=1e-12)
        a_gram = torch.einsum("kri,jsi->kjrs", a_norm, a_norm)
        a_vals.append(float((a_gram[pairs[0], pairs[1]] ** 2).sum().item() / denom))

        b_norm = F.normalize(lora_B, p=2, dim=1, eps=1e-12)
        b_gram = torch.einsum("ior,jos->ijrs", b_norm, b_norm)
        b_vals.append(float((b_gram[pairs[0], pairs[1]] ** 2).sum().item() / denom))
    return {
        "a_ortho_mean": round(sum(a_vals) / max(1, len(a_vals)), 6),
        "b_ortho_mean": round(sum(b_vals) / max(1, len(b_vals)), 6),
        "bi_ortho_total": round((sum(a_vals) + sum(b_vals)) / max(1, len(a_vals)), 6),
    }


# ---------------------------------------------------------------- merging


def task_vectors(state):
    """Dense Conv1D-layout task vectors ``tau[name][k] = s * A_k^T B_k^T`` (``[in, out]``)."""
    cfg = state["config"]
    scale = float(cfg["alpha"]) / float(cfg["rank"])
    out = {}
    for name, tensors in state["modules"].items():
        lora_A = tensors["A"].double()
        lora_B = tensors["B"].double()
        out[name] = torch.stack(
            [scale * lora_A[k].transpose(0, 1) @ lora_B[k].transpose(0, 1) for k in range(lora_A.size(0))]
        )
    return out


def subspace_sum_merge(vectors_dict, lam):
    """BORD Scaled Subspace Sum: ``lam * sum_{k=1}^K tau_k`` per module."""
    lam = float(lam)
    return {name: lam * vecs.sum(dim=0) for name, vecs in vectors_dict.items()}


def ties_merge(vectors, density=0.5, lam=0.8):
    """TIES merging (Yadav et al., 2023) kept for ablation comparison (A6)."""
    num = vectors.size(0)
    flat = vectors.reshape(num, -1)
    if density < 1.0:
        keep = max(1, int(round(density * flat.size(1))))
        thresh = flat.abs().kthvalue(flat.size(1) - keep + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    else:
        trimmed = flat
    sign = torch.sign(trimmed.sum(dim=0, keepdim=True))
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    summed = torch.where(agree, trimmed, torch.zeros_like(trimmed)).sum(dim=0)
    count = agree.sum(dim=0).clamp_min(1)
    merged = summed / count
    return (lam * merged).reshape(vectors.shape[1:])


def fold_into_model(model, deltas):
    """Add Conv1D-layout ``deltas[name]`` (``[in, out]``) to the base weights in place."""
    core = unwrap_model(model)
    with torch.no_grad():
        for name, delta in deltas.items():
            module = _get_module(core, name)
            _, _, is_conv = _conv_shape(module)
            update = delta if is_conv else delta.transpose(0, 1)
            module.weight.add_(update.to(device=module.weight.device, dtype=module.weight.dtype))
    return core
