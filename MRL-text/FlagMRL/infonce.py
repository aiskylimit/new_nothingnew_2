"""InfoNCE on the aggregated flag representation, with frozen pair weights."""

import math

import torch


@torch.no_grad()
def loss_and_grad(U, a_col, near, far, *, eps, lambda_neg=1.0, temperature=0.07):
    """Differentiate InfoNCE through x @ U @ sqrt(A), updating only U.

    Use the same regularized cosine as spherical and the existing pair builder:
    one positive per valid query, optional duplicate-ID exclusion, and uniform
    or hard negative weights. Rescale each row's negative weights to sum to its
    negative count, so uniform weighting gives the ordinary InfoNCE denominator.
    Hard mode preserves relative negative weights from the frozen embeddings.
    Average over valid queries. lambda_neg is unused, as in trace_ratio.
    """
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("The squared-norm regularizer eps must be positive and finite.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("InfoNCE temperature must be positive and finite.")
    with torch.enable_grad(), torch.autocast(device_type=U.device.type, enabled=False):
        basis = U.detach().float().requires_grad_(True)
        scale = a_col.detach().float().sqrt()

        def cosine_matrix(pairs):
            query, target = (t.detach().float() for t in pairs[:2])
            eq, et = (query @ basis) * scale, (target @ basis) * scale
            eq = eq / (eq.square().sum(-1, keepdim=True) + eps).sqrt()
            et = et / (et.square().sum(-1, keepdim=True) + eps).sqrt()
            return eq @ et.T

        near_weights, far_weights = near[2].detach().float(), far[2].detach().float()
        query_weights = near_weights.sum(dim=1)
        valid = (query_weights > 0) & (far_weights.sum(dim=1) > 0)
        if not valid.any():
            zero = basis.new_zeros(())
            return zero, torch.zeros_like(basis), {"flag_infonce": zero}

        near_cosine = cosine_matrix(near)
        far_cosine = near_cosine if near[0] is far[0] and near[1] is far[1] else cosine_matrix(far)
        positive_indices = near_weights[valid].argmax(dim=1)
        positive = near_cosine[valid].gather(1, positive_indices[:, None]) / temperature
        negative_weights = far_weights[valid]
        negative_count = (negative_weights > 0).sum(dim=1, keepdim=True)
        negative_weights = negative_weights / negative_weights.sum(dim=1, keepdim=True) * negative_count
        # Zero weights (positive columns and excluded IDs) become -inf logits.
        negative = far_cosine[valid] / temperature + negative_weights.log()
        log_denominator = torch.logsumexp(torch.cat((positive, negative), dim=1), dim=1)
        losses = log_denominator - positive.squeeze(1)
        weights = query_weights[valid] / query_weights[valid].sum()
        loss = (weights * losses).sum()
        gradient, = torch.autograd.grad(loss, basis)
        return loss.detach(), gradient.detach(), {"flag_infonce": loss.detach()}