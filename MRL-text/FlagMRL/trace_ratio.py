"""Aggregated and per-prefix trace objectives for the orthonormal flag basis."""

import math

import torch


def _scatter_by_coordinate(basis, near, far):
    # Positive weights have one nonzero per valid query. Pair differences
    # avoid cancellation when matched embeddings are nearly identical.
    query, target, pair_weights = (t.detach().float() for t in near)
    rows, columns = pair_weights.nonzero(as_tuple=True)
    delta = query[rows] - target[columns]
    projected = delta @ basis
    positive_weights = pair_weights[rows, columns, None]
    pos_action = delta.T @ (positive_weights * projected)  # C_pos @ U
    positive = (positive_weights * projected.square()).sum(dim=0)

    query, target, pair_weights = (t.detach().float() for t in far)
    # Center both pools by the SAME vector: pair differences are unchanged.
    # Weighted second moments avoid B-by-B-by-d differences and d-by-d
    # scatters. Centering also reduces cancellation in these moments.
    center = query.mean(dim=0, keepdim=True)
    query, target = query - center, target - center
    q_projected, p_projected = query @ basis, target @ basis
    q_action = pair_weights.sum(dim=1, keepdim=True) * q_projected - pair_weights @ p_projected
    p_action = pair_weights.sum(dim=0)[:, None] * p_projected - pair_weights.T @ q_projected
    neg_action = query.T @ q_action + target.T @ p_action  # C_neg @ U
    negative = ((q_projected * q_action).sum(dim=0)
                + (p_projected * p_action).sum(dim=0))

    return positive, negative, pos_action, neg_action


@torch.no_grad()
def loss_and_grad(U, a_col, near, far, *, eps, lambda_neg=1.0):
    """Return -tr(P_U C_neg)/(tr(P_U C_pos)+eps) and its Euclidean gradient.

    Inputs follow the spherical objective's detached, normalized embeddings and
    pair weights. With one positive per query and uniform negatives these give
    C_pos = sum_i delta_ii delta_ii.T/B and
    C_neg = sum_{i != j} delta_ij delta_ij.T/(B*(B-1)).
    The existing a_col holds W's diagonal, including the full-dimensional level.
    Aggregate traces BEFORE division; do not normalize projected coordinates.
    lambda_neg is unused: both scatters enter the ratio with coefficient one.
    """
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("The trace-ratio denominator regularizer eps must be positive and finite.")
    with torch.autocast(device_type=U.device.type, enabled=False):
        basis, weights = U.detach().float(), a_col.detach().float()

        pos, neg, pos_action, neg_action = _scatter_by_coordinate(basis, near, far)
        positive, negative = pos @ weights, neg @ weights

        denominator = positive + eps
        ratio = negative / denominator
        loss = -ratio
        # H = -2/D * (C_neg - (N/D)*C_pos) @ U @ W.
        gradient = (-2 / denominator) * (neg_action - ratio * pos_action) * weights
        if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite trace-ratio flag loss or gradient.")
        return loss, gradient, {
            "flag_pos_scatter": positive,
            "flag_neg_scatter": negative,
            "flag_trace_ratio": ratio,
        }


@torch.no_grad()
def prefix_loss_and_grad(U, a_col, near, far, *, dims, eps, lambda_neg=1.0):
    """Mean log((positive scatter + eps) / (negative scatter + eps)) over proper prefixes."""
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite.")
    with torch.autocast(device_type=U.device.type, enabled=False):
        basis = U.detach().float()
        gradient = torch.zeros_like(basis)
        prefixes = [d for d in dims if d < basis.size(1)]
        if not prefixes:
            return basis.new_zeros(()), gradient, {}

        # One pair of scatter actions serves every nested prefix.
        width = prefixes[-1]
        pos, neg, pos_action, neg_action = _scatter_by_coordinate(basis[:, :width], near, far)
        ends = torch.tensor(prefixes, device=basis.device) - 1
        positive = pos.cumsum(0)[ends] + eps
        negative = neg.cumsum(0)[ends] + eps
        log_ratios = negative.log() - positive.log()
        # Column j appears in every prefix that ends at or after j.
        coeff = basis.new_zeros(2, width)
        coeff[:, ends] = torch.stack((positive, negative)).reciprocal()
        pos_coeff, neg_coeff = coeff.flip([1]).cumsum(1).flip([1])
        gradient[:, :width] = (2 / len(prefixes)) * (pos_action * pos_coeff - neg_action * neg_coeff)
        metrics = {f"flag_log_ratio_dim_{d}": value for d, value in zip(prefixes, log_ratios)}
        return -log_ratios.mean(), gradient, metrics
