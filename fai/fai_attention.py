"""Teacher-only Qwen3 attention for the FAI-OPSD draft (Transformers 4.57.1)."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from transformers.models.qwen3.modeling_qwen3 import repeat_kv


_BACKEND = "opsd_fai"
_QUERY_CHUNK = 128


@dataclass
class _State:
    eligible: torch.Tensor
    threshold: torch.Tensor
    prediction: torch.Tensor
    previous: torch.Tensor | None = None
    next_layer: int = 0
    stats: torch.Tensor | None = None


_ACTIVE = ContextVar("opsd_fai_state", default=None)


def _attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    state = _ACTIVE.get()
    if state is None or module.layer_idx != state.next_layer:
        raise RuntimeError("FAI expects one ordered, uncached Qwen3 teacher forward.")
    length = query.shape[-2]
    if key.shape[-2] != length or state.prediction.shape[-1] != length or attention_mask is None:
        raise RuntimeError("FAI requires full teacher sequences with a causal attention mask.")

    keys = repeat_kv(key, module.num_key_value_groups).transpose(-1, -2)
    values = repeat_kv(value, module.num_key_value_groups)
    output = torch.empty_like(query)
    candidates = torch.empty_like(state.eligible)
    removed_mass = None
    if state.stats is not None and state.previous is not None:
        # Per-example key selector, broadcast across heads. Avoid another
        # full attention-sized tensor just to measure removed mass.
        blocked_keys = state.previous[:, None, :, None].float()
        removed_mass = torch.zeros((), device=query.device)
        active_examples = state.prediction.any(dim=-1, keepdim=True)
        state.stats[module.layer_idx, 0] = (state.previous & active_examples).sum()
    # Chunk queries to bound eager attention temporaries; every softmax still
    # sees all keys (including those whose contributions will be zeroed).
    for start in range(0, length, _QUERY_CHUNK):
        end = min(start + _QUERY_CHUNK, length)
        scores = (query[:, :, start:end] @ keys) * scaling
        scores = scores + attention_mask[:, :, start:end, :length]
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        del scores
        diagonal = probs[..., start:end].diagonal(dim1=-2, dim2=-1).mean(dim=1)
        candidates[:, start:end] = state.eligible[:, start:end] & (diagonal > state.threshold[:, start:end])
        if removed_mass is not None:
            with torch.autocast(query.device.type, enabled=False):
                mass = (probs @ blocked_keys).squeeze(-1)
            removed_mass += (mass * state.prediction[:, None, start:end]).sum()

        weights = probs.to(query.dtype)
        del probs
        if state.previous is not None:
            edges = state.prediction[:, None, start:end, None] & state.previous[:, None, None, :]
            weights.masked_fill_(edges, 0)
        weights = F.dropout(weights, p=dropout, training=module.training)
        output[:, :, start:end] = weights @ values
        del weights

    if removed_mass is not None:
        state.stats[module.layer_idx, 1] = removed_mass
    if state.stats is not None:
        state.stats[module.layer_idx, 3] = state.prediction.sum() * query.shape[1]
    state.previous = candidates
    state.next_layer += 1
    return output.transpose(1, 2).contiguous(), None


AttentionInterface.register(_BACKEND, _attention)
AttentionMaskInterface.register(_BACKEND, eager_mask)


@contextmanager
def teacher_fai(config, reference, teacher_mask, prompt_length, valid_completion, strength, collect_stats=False):
    """Bind fresh masks for one detached teacher call and restore the student backend."""
    if torch.is_grad_enabled():
        raise RuntimeError("FAI must run in a detached teacher forward.")
    reference = F.pad(reference, (0, valid_completion.shape[1]), value=False)
    nonpadding = teacher_mask.bool()
    reference = reference & nonpadding
    eligible = reference & (nonpadding.long().cumsum(dim=-1) > 1)
    threshold = strength / reference.long().cumsum(dim=-1).clamp_min(1).float()
    prediction = torch.zeros_like(reference)
    prediction[:, prompt_length - 1 : -1] = valid_completion
    prediction &= nonpadding
    stats = None
    if collect_stats:
        # Columns: blocked tokens, removed mass, reference tokens, valid query heads.
        stats = torch.zeros((config.num_hidden_layers, 4), device=reference.device)
        stats[:, 2] = (reference & prediction.any(dim=-1, keepdim=True)).sum()
    token = _ACTIVE.set(_State(eligible, threshold, prediction, stats=stats))
    old_backend = config._attn_implementation
    try:
        config._attn_implementation = _BACKEND
        yield stats
        if _ACTIVE.get().next_layer != config.num_hidden_layers:
            raise RuntimeError("FAI did not run in every Qwen3 teacher layer.")
    finally:
        config._attn_implementation = old_backend
        _ACTIVE.reset(token)
