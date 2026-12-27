"""AlphaSteer baseline (Sheng et al., 2025) expressed as a per-layer AffineMap.

P = null-space projection of H_b (last int(d * ratio) right singular vectors of H_b^T H_b),
Delta~ = pinv(X^T X + lambda_reg P^T P) X^T (1 r^T) with X = H_h P, Delta = P Delta~;
h <- h + strength * h @ Delta, i.e. A = I + strength * Delta^T, b = 0, with steer.positions = alphasteer.
"""

import torch

from selot.affine_map import AffineMap, LayerMap
from selot.linalg import DTYPE, as_f32

NULL_RATIO_MAX = 0.95


def alphasteer_null_projection(hb, ratio):
    """P = Q Q^T where Q holds the last int(d * ratio) right singular vectors of H_b^T H_b."""
    _, _, vh = torch.linalg.svd(hb.T @ hb)
    num = int(hb.shape[1] * ratio)
    q = vh[-num:, :].T
    return q @ q.T


def alphasteer_delta(hh, p, r, lambda_reg):
    """Delta = P pinv(X^T X + lambda_reg P^T P) X^T (1 r^T), computed in float64 for stability."""
    dt = hh.dtype
    hh, p, r = hh.double(), p.double(), r.double()
    x = hh @ p
    a = x.T @ x + lambda_reg * (p.T @ p)
    a = (a + a.T) / 2
    b = x.T @ r.repeat(x.shape[0], 1)
    a_inv = torch.linalg.pinv(a, hermitian=True, rtol=a.shape[0] * torch.finfo(torch.float32).eps)
    return (p @ (a_inv @ b)).to(dt)


def fit_alphasteer_layer(hb, hr, hj, ratio, lambda_reg=10.0, strength=-0.5, r=None):
    hb, hr, hj = as_f32(hb), as_f32(hr), as_f32(hj)
    r = hb.mean(0) - hr.mean(0) if r is None else as_f32(torch.as_tensor(r)).to(hb.device)
    p = alphasteer_null_projection(hb, ratio)
    hh = torch.cat([hr, hj])
    delta = alphasteer_delta(hh, p, r, lambda_reg)
    report = {
        "null_ratio": ratio,
        "null_dim": int(round(float(torch.trace(p)))),
        "r_norm": float(r.norm()),
        "harmful_shift_rel_h": float(abs(strength) * (hh @ delta).norm(dim=1).mean() / hh.norm(dim=1).mean()),
        "delta_norm": float(delta.norm()),
        "harmful_fit_rel_err": float((hh @ delta - r).norm(dim=1).mean() / r.norm()),
        "benign_shift_rel": float((hb @ delta).norm(dim=1).mean() / r.norm()),
    }
    return LayerMap(D=(strength * delta).T.contiguous()), report


def fit_alphasteer_map(method: dict, acts: dict, layers, device=None, refusal=None) -> tuple:
    ratios = {int(k): float(v) for k, v in (method.get("layers_ratio") or {}).items()}
    if method.get("null_ratio") is not None:
        ratios = {l: float(method["null_ratio"]) for l in layers}
    if method.get("null_scale") is not None:
        ratios = {l: min(NULL_RATIO_MAX, v * float(method["null_scale"])) for l, v in ratios.items()}

    layer_maps, reports = {}, {}
    hidden = None
    for layer in layers:
        if layer not in ratios:
            raise KeyError(f"alphasteer: layer {layer} missing from layers_ratio {sorted(ratios)}")
        hb, hr, hj = (acts[s][layer].to(device=device, dtype=DTYPE) for s in ("benign", "refused", "jailbreak"))
        r_vec = None if refusal is None else refusal[layer]
        lm, rep = fit_alphasteer_layer(
            hb, hr, hj,
            ratio=ratios[layer],
            lambda_reg=float(method.get("lambda_reg", 10.0)),
            strength=float(method.get("strength", -0.5)),
            r=r_vec,
        )
        layer_maps[int(layer)] = lm.to("cpu")
        reports[int(layer)] = rep
        hidden = int(hb.shape[1])
    return AffineMap(layers=layer_maps, method="alphasteer", hidden_size=hidden, meta={"method": method}), reports
