"""Teacher-only Qwen3 attention for the FAI-OPSD draft (Transformers 4.57.1)."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.modeling_utils import AttentionInterface
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

import fai_stats as fs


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
    stats_masks: tuple | None = None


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
    row = state.stats[module.layer_idx] if state.stats is not None else None
    if row is not None:
        reference, answer, reasoning, valid, position, edges = state.stats_masks
        blocked = state.previous if state.previous is not None else torch.zeros_like(reference)
        selectors = torch.stack((reference, blocked), dim=-1)[:, None].float()
        mass_sum = torch.zeros(2, device=query.device)
        diagonal_values = torch.empty_like(state.threshold)
        row[fs.BLOCKED] = (blocked & reference).sum()
        row[fs.ANSWER_BLOCKED] = (blocked & answer).sum()
        row[fs.REASONING_BLOCKED] = (blocked & reasoning).sum()
        row[fs.QUERY_HEADS] = state.prediction.sum() * query.shape[1]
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
        if row is not None:
            diagonal_values[:, start:end] = diagonal
            with torch.autocast(query.device.type, enabled=False):
                mass = probs @ selectors
            mass_sum += (mass * state.prediction[:, None, start:end, None]).sum(dim=(0, 1, 2))

        weights = probs.to(query.dtype)
        del probs
        if state.previous is not None:
            blocked_edges = state.prediction[:, None, start:end, None] & state.previous[:, None, None, :]
            weights.masked_fill_(blocked_edges, 0)
        weights = F.dropout(weights, p=dropout, training=module.training)
        output[:, :, start:end] = weights @ values
        del weights

    if row is not None:
        row[fs.REFERENCE_MASS], row[fs.REMOVED_MASS] = mass_sum.unbind()
        for index, values in enumerate((diagonal_values, state.threshold, diagonal_values * position)):
            fs.add_histogram(row, index, values, valid, edges)
    state.previous = candidates
    state.next_layer += 1
    return output.transpose(1, 2).contiguous(), None


AttentionInterface.register(_BACKEND, _attention)
AttentionMaskInterface.register(_BACKEND, eager_mask)


@contextmanager
def teacher_fai(config, reference, teacher_mask, prompt_length, valid_completion, strength, collect_stats=False,
                answer_mask=None):
    """Bind fresh masks for one detached teacher call and restore the student backend."""
    if torch.is_grad_enabled():
        raise RuntimeError("FAI must run in a detached teacher forward.")
    reference = F.pad(reference, (0, valid_completion.shape[1]), value=False)
    nonpadding = teacher_mask.bool()
    reference = reference & nonpadding
    eligible = reference & (nonpadding.long().cumsum(dim=-1) > 1)
    position = reference.long().cumsum(dim=-1).clamp_min(1).float()
    threshold = strength / position
    prediction = torch.zeros_like(reference)
    prediction[:, prompt_length - 1 : -1] = valid_completion
    prediction &= nonpadding
    stats = None
    stats_masks = None
    if collect_stats:
        stats = fs.empty_stats(config.num_hidden_layers, reference.device)
        active = prediction.any(dim=-1, keepdim=True)
        reference = reference & active
        answer = (F.pad(answer_mask, (0, valid_completion.shape[1]), value=False) & reference
                  if answer_mask is not None else torch.zeros_like(reference))
        boxed = answer.any(dim=-1, keepdim=True)
        reasoning = reference & boxed & ~answer
        for index, mask in ((fs.REFERENCE, reference), (fs.ANSWER, answer), (fs.REASONING, reasoning),
                            (fs.EXAMPLES, active), (fs.BOXED_EXAMPLES, boxed), (fs.ROLLOUT, prediction)):
            stats[:, index] = mask.sum()
        stats_masks = reference, answer, reasoning, eligible & active, position, position.new_tensor(fs.EDGES)
    token = _ACTIVE.set(_State(eligible, threshold, prediction, stats=stats, stats_masks=stats_masks))
    old_backend = config._attn_implementation
    try:
        config._attn_implementation = _BACKEND
        yield stats
        if _ACTIVE.get().next_layer != config.num_hidden_layers:
            raise RuntimeError("FAI did not run in every Qwen3 teacher layer.")
    finally:
        config._attn_implementation = old_backend
        _ACTIVE.reset(token)
