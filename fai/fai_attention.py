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
import cat_stats as cs
from cat_attention import transport_reference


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
    grounding: torch.Tensor | None = None
    reference_keys: torch.Tensor | None = None
    reference: torch.Tensor | None = None
    nonpadding: torch.Tensor | None = None
    cat_stats: torch.Tensor | None = None
    fai_last4: bool = False
    cat_last_layers: int = 0
    cat_suppress: bool = False
    cat_utility_aware: bool = False
    prediction_start: int = 0
    mask_start: int = 0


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
    cat = state.grounding is not None
    apply_cat = cat and state.previous is not None and (
        not state.cat_last_layers or module.layer_idx >= state.mask_start
    )
    apply_fai = state.previous is not None and not cat and (
        not state.fai_last4 or module.layer_idx >= state.mask_start
    )
    blocked = state.previous if apply_fai else torch.zeros_like(state.eligible)
    cat_row = state.cat_stats[module.layer_idx] if state.cat_stats is not None else None
    if cat:
        grounding = state.grounding
        next_grounding = torch.empty_like(grounding)
        if apply_cat:
            keys_by_grounding = state.reference_keys.gather(-1, grounding.gather(-1, state.reference_keys).argsort(dim=-1))
            sorted_grounding = grounding.gather(-1, keys_by_grounding)
            sorted_reference = state.reference.gather(-1, keys_by_grounding)
            sorted_donors = state.previous.gather(-1, keys_by_grounding)
        if cat_row is not None:
            cat_row[cs.ROWS] = state.prediction.sum() * query.shape[1]
            if not apply_cat:
                reference_column = state.reference[:, None, :, None].float()
    row = state.stats[module.layer_idx] if state.stats is not None else None
    if row is not None:
        reference, answer, reasoning, valid, position, edges = state.stats_masks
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

        if apply_cat:
            # Utility ranking only needs rows at or after the first prediction.
            transport_start = max(start, state.prediction_start) if state.cat_utility_aware else start
            if transport_start < end:
                transport_reference(probs[..., transport_start - start :, :], keys_by_grounding, sorted_grounding,
                                    sorted_donors, sorted_reference, state.prediction[:, transport_start:end],
                                    stats=cat_row, suppress=state.cat_suppress, utility_aware=state.cat_utility_aware)
        elif cat_row is not None:
            with torch.autocast(query.device.type, enabled=False):
                reference_mass = (probs @ reference_column).squeeze(-1)
            mass = (reference_mass * state.prediction[:, None, start:end]).sum()
            cat_row[cs.REF_BEFORE] += mass
            cat_row[cs.REF_AFTER] += mass
        weights = probs.to(query.dtype)
        del probs
        if apply_fai:
            blocked_edges = state.prediction[:, None, start:end, None] & blocked[:, None, None, :]
            weights.masked_fill_(blocked_edges, 0)
        weights = F.dropout(weights, p=dropout, training=module.training)
        if cat:
            # Roll out the same attention weights consumed by the value product.
            with torch.autocast(query.device.type, enabled=False):
                propagated = (weights.float() @ grounding[:, None, :, None]).squeeze(-1).mean(dim=1)
            next_grounding[:, start:end] = 0.5 * (grounding[:, start:end] + propagated)
        output[:, :, start:end] = weights @ values
        del weights

    if row is not None:
        row[fs.REFERENCE_MASS], row[fs.REMOVED_MASS] = mass_sum.unbind()
        for index, values in enumerate((diagonal_values, state.threshold, diagonal_values * position)):
            fs.add_histogram(row, index, values, valid, edges)
    state.previous = candidates
    if cat:
        state.grounding = next_grounding.masked_fill_(~state.nonpadding, 0)
    state.next_layer += 1
    return output.transpose(1, 2).contiguous(), None


AttentionInterface.register(_BACKEND, _attention)
AttentionMaskInterface.register(_BACKEND, eager_mask)


@contextmanager
def teacher_fai(config, reference, teacher_mask, prompt_length, valid_completion, strength, collect_stats=False,
                answer_mask=None, question_mask=None, fai_last4=False, cat_last4=False, cat_last_layers=0,
                cat_suppress=False, cat_utility_aware=False):
    """Bind fresh masks for one detached teacher call and restore the student backend."""
    if question_mask is not None and fai_last4:
        raise ValueError("CAT and fai_last4 cannot be used together.")
    cat_last_layers = cat_last_layers or (4 if cat_last4 else 0)
    if cat_last_layers and question_mask is None:
        raise ValueError("Layer-limited CAT requires a question mask.")
    if cat_suppress and question_mask is None:
        raise ValueError("CAT-Suppress requires a question mask.")
    if cat_utility_aware and question_mask is None:
        raise ValueError("Utility-aware CAT requires a question mask.")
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
    if collect_stats and question_mask is None:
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
    state = _State(eligible, threshold, prediction, stats=stats, stats_masks=stats_masks,
                   fai_last4=fai_last4, cat_last_layers=cat_last_layers, cat_suppress=cat_suppress,
                   cat_utility_aware=cat_utility_aware, prediction_start=prompt_length - 1,
                   mask_start=max(0, config.num_hidden_layers - (cat_last_layers or 4)))
    if question_mask is not None:
        if collect_stats:
            state.cat_stats = cs.empty_cat_stats(config.num_hidden_layers, reference.device)
            active = prediction.any(dim=-1, keepdim=True)
            state.cat_stats[:, cs.EXAMPLES] = active.sum()
            state.cat_stats[:, cs.REFERENCE_TOKENS] = (reference & active).sum()
            state.cat_stats[:, cs.ROLLOUT_TOKENS] = prediction.sum()
        state.grounding = (F.pad(question_mask, (0, valid_completion.shape[1]), value=False) & nonpadding).float()
        state.reference_keys = reference.long().topk(int(reference.sum(-1).max()), dim=-1).indices
        state.reference = reference
        state.nonpadding = nonpadding
    token = _ACTIVE.set(state)
    old_backend = config._attn_implementation
    try:
        config._attn_implementation = _BACKEND
        yield state.cat_stats if question_mask is not None else stats
        if _ACTIVE.get().next_layer != config.num_hidden_layers:
            raise RuntimeError("FAI did not run in every Qwen3 teacher layer.")
    finally:
        config._attn_implementation = old_backend
        _ACTIVE.reset(token)
