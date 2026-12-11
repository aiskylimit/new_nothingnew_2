"""Intra-reference Contextual Attention Transport (CAT-OPSD v2, §3–4)."""

import torch

import cat_stats as cs


def transport_reference(probs, keys, grounding, donors, reference, prediction, rho=cs.CAT_RHO, stats=None,
                        *, suppress=False):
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
    z = torch.nn.functional.pad((gaps * suffix[..., 1:]).flip((-1,)).cumsum(-1).flip((-1,)), (0, 1))
    feasible = z > 1e-12
    active_rows = prediction[:, None, :]
    eligible = donor & active_rows[..., None]
    d = a.masked_fill(~(eligible & feasible), 0)
    total = d.sum(-1, keepdim=True)
    cap = rho * a.masked_fill(~ref, 0).sum(-1, keepdim=True)
    d = d * (cap / torch.where(total > 0, total, 1)).clamp_max(1)
    transported = d.sum(-1)
    updated = a - d
    if not suppress:
        # Sum donor contributions via the dual prefix integral.
        source = d / torch.where(feasible, z, 1)
        incoming = recipient * torch.nn.functional.pad((gaps * source.cumsum(-1)[..., :-1]).cumsum(-1), (1, 0))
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
        change = after - before
        residual = change + transported if suppress else change
        stats[cs.REF_ERROR] += (residual.abs() * active_rows).sum()
        stats[cs.ROW_ERROR] += (change.abs() * active_rows).sum()
        stats[cs.GAIN] += ((updated - a) * grounding[:, None, None, :]).sum()
    probs.scatter_(-1, index, updated)
    return transported
