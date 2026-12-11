"""Intra-reference Contextual Attention Transport (CAT-OPSD v2, §3–4)."""

import torch
from torch.nn import functional as F

import cat_stats as cs


def _grounding_utility(gaps, suffix, z, normalizer):
    # If Q_j = sum_k a_k [g_k - g_j]_+^2, its adjacent difference is
    # 2 gap_j Z_(j+1) + gap_j^2 suffix_(j+1). Thus gamma_j = Q_j / Z_j
    # can be computed without building a donor-by-receiver matrix.
    terms = gaps * (2 * z[..., 1:] + gaps * suffix[..., 1:])
    squared_gain = F.pad(terms.flip((-1,)).cumsum(-1).flip((-1,)), (0, 1))
    return squared_gain / normalizer


def _allocate_by_utility(available, cap, gamma):
    order = gamma.argsort(dim=-1, descending=True, stable=True)
    ranked = available.gather(-1, order)
    spent_before = F.pad(ranked[..., :-1].cumsum(-1), (1, 0))
    allocation = torch.minimum(ranked, (cap - spent_before).clamp_min(0))
    return torch.empty_like(available).scatter_(-1, order, allocation)


def _allocate_proportionally(available, cap, total):
    return available * (cap / torch.where(total > 0, total, 1)).clamp_max(1)


def transport_reference(probs, keys, grounding, donors, reference, prediction, rho=cs.CAT_RHO, stats=None,
                        *, suppress=False, utility_aware=False):
    """Move mass in-place in FP32, using grounding-sorted reference keys only.

    Eligibility is encoded by the reference/donor masks and the original causal
    softmax (invisible keys have zero probability). No donor×recipient tensor.
    Suppression discards the same donor mass that transport would redistribute.
    Returns the mass removed from donors per head/query.
    """
    index = keys[:, None, None, :].expand(*probs.shape[:-1], -1)
    a = probs.gather(-1, index)
    ref = reference[:, None, None, :]
    donor = donors[:, None, None, :] & ref
    gaps = grounding.diff(dim=-1)[:, None, None, :]

    # A donor can receive from a less grounded donor. Use the original row
    # for both transfers so incoming mass is not redistributed again.
    recipient = a.masked_fill(~ref, 0)
    suffix = recipient.flip((-1,)).cumsum(-1).flip((-1,))
    # Z_j = sum over adjacent grounding gaps to the right of j, each
    # weighted by the total recipient mass beyond that gap.
    z = F.pad((gaps * suffix[..., 1:]).flip((-1,)).cumsum(-1).flip((-1,)), (0, 1))
    feasible = z > 1e-12
    active_rows = prediction[:, None, :]
    eligible = donor & active_rows[..., None]
    available = a.masked_fill(~(eligible & feasible), 0)
    total = available.sum(-1, keepdim=True)
    cap = rho * a.masked_fill(~ref, 0).sum(-1, keepdim=True)
    normalizer = torch.where(feasible, z, 1)
    if utility_aware:
        gamma = _grounding_utility(gaps, suffix, z, normalizer)
        d = _allocate_by_utility(available, cap, gamma)
        if stats is not None:
            d_prop = _allocate_proportionally(available, cap, total)
            gain_prop = (d_prop * gamma).sum(-1)
            gain_util = (d * gamma).sum(-1)
            stats[cs.GAIN_PROPORTIONAL] += gain_prop.sum()
            stats[cs.GAIN_UTILITY_AWARE] += gain_util.sum()
            stats[cs.GAIN_IMPROVEMENT] += (gain_util - gain_prop).sum()
            del d_prop
        del gamma
    else:
        d = _allocate_proportionally(available, cap, total)
    transported = d.sum(-1)
    updated = a - d
    if not suppress:
        # Sum donor contributions via the dual prefix integral.
        source = d / normalizer
        incoming = recipient * F.pad((gaps * source.cumsum(-1)[..., :-1]).cumsum(-1), (1, 0))
        updated = updated + incoming
    if stats is not None:
        before = a.masked_fill(~ref, 0).sum(-1)
        after = updated.masked_fill(~ref, 0).sum(-1)
        observed = eligible & (a > 0)
        stats[cs.ACTIVE] += (transported > 0).sum()
        stats[cs.REF_BEFORE] += (before * active_rows).sum()
        stats[cs.REF_AFTER] += (after * active_rows).sum()
        stats[cs.MOVED] += transported.sum()
        stats[cs.DONORS] += observed.sum()
        stats[cs.INFEASIBLE] += (observed & ~feasible).sum()
        stats[cs.DONOR_MASS] += a.masked_fill(~observed, 0).sum()
        stats[cs.FEASIBLE_MASS] += total.sum()
        stats[cs.BINDING] += (total > cap + 1e-8).sum()
        stats[cs.FEASIBLE_ROWS] += (total > 0).sum()
        change = after - before
        residual = change + transported if suppress else change
        stats[cs.REF_ERROR] += (residual.abs() * active_rows).sum()
        stats[cs.ROW_ERROR] += (change.abs() * active_rows).sum()
        stats[cs.GAIN] += ((updated - a) * grounding[:, None, None, :]).sum()
    probs.scatter_(-1, index, updated)
    return transported
