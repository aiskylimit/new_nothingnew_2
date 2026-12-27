"""SELOT fit at one layer (proposal Sec. 3.2, Algorithm 1), all in float32.

Inputs are last-prompt-token activations of the unmodified model, as rows:
    Hb (benign, n_b x d), Hr (refused harmful, n_r x d), Hj (jailbreaks, n_j x d).

Steps
    (b) mu_pool = (n_j mu_j + n_r mu_r)/(n_j + n_r);  P = top-k right singular vectors of [Hj; Hr] - mu_pool
    (c) y = P^T (h - mu_pool);  (A_k, b_k) = Gaussian OT from N(m_j, S_j + eps I) to N(m_r, S_r + eps I)
        delta*(y) = (A_k - I) y + b_k  for every jailbreak                                   (Eq. 6)
    (d) psi(h) = [Q^T (h - mu_all); 1]                                                       (Eq. 7)
        soft:  M* = T Omega Psi^T (Psi Omega Psi^T + gamma I)^-1                             (Eq. 10)
               weights 1/n_j (jailbreak, target delta*), beta/n_b (benign, target 0), beta_r/n_r (refused, 0)
        hard:  M = M~ N_b, N_b = projector on the small-eigenvalue eigenvectors of Psi_b Psi_b^T;
               M~ fit on Dj and Dr only
    g(h) = P M psi(h) = U V^T h + b0  with  U = P,  V = Q W^T,  b0 = P (c - W Q^T mu_all),  M = [W | c]

Sample weights (optional) w_r, w_j on the refused and jailbreak rows (inverse topic frequency): every mean,
covariance and PCA over Hr / Hj is weighted, and the ridge weights 1/n_j, beta_r/n_r become w_j, beta_r w_r
(normalised to sum 1). No weights = the unweighted fit above.

Selector options (Table 4): "topm" (Q = top-m PCs of all three sets), "y" (Q = P, mu_all = mu_pool,
i.e. psi = [y; 1]), "full" (Q = I), "topm_p" (SElOT v5, paper Sec. 3.2: Q~ = an orthonormal basis of span[P, Q], so
the selector contains the transport coordinates; m = 0 gives Q~ = P centred on mu_all).

SElOT v6 (selector "shared", paper "one subspace" Sec. 3.1): one basis Q = top-m PCs of Dj u Dr u Db with each set
given equal total weight, centred on the weighted mean mu; the OT map, the targets and the field all use
u = Q^T (h - mu) (P = Q, k = m), psi = [u; 1], g = Q M psi.

SElOT v5 (paper Sec. 3.3): select_km() picks (k, m) from grids without generation, by the value of objective (8) on
held-out rows of the three fit sets (a fixed random share of each set), divided by its value at M = 0 so that
different k (different targets) compare; the final map is then fitted on every row with the chosen (k, m). Target options: "ot" (delta*) or "constant" (m_r - m_j for every
jailbreak, the RQ2 ablation), or "split": delta* = (m_r - m_j) + (A_k - I)(y - m_j), shared + individual part. The map is
the "ot" one, and the individual part is fitted again on its own (same features, weights, ridge; the ridge is linear in
the target, so M* = M_shared + M_ind, M_shared = the "constant" fit). Steering at alpha > 1 then scales g_shared only
(LayerMap.step); at alpha <= 1 it equals "ot".
"""

from dataclasses import dataclass

import torch

from selot.affine_map import LayerMap
from selot.gaussian_ot import check_ot_map, gaussian_ot_map
from selot.linalg import DTYPE, as_f32, mean_cov, norm_weights, pca_basis, sym, weighted_ridge, wmean


@dataclass
class SelotParams:
    k: int = 5                  # transport subspace size
    m: int = 256                # selector feature size (selector="topm")
    beta: float = 100.0         # benign cost
    beta_r: float = 1.0         # refused-harmful cost
    gamma: float = 1e-3         # ridge
    eps: float = 1e-4           # covariance shrinkage
    variant: str = "soft"       # soft | hard
    selector: str = "topm"      # topm | y | full
    target: str = "ot"          # ot | constant | split (ot, with alpha > 1 on the shared part only)
    null_rel_tol: float = 1e-3  # hard variant: eigenvalue < tol * max eigenvalue counts as null
    min_null_ratio: float = 0.0 # hard variant: keep at least this fraction of the m+1 directions
    span_tol: float = 1e-5      # topm_p: columns of [P, Q] whose singular value < tol * the largest are dropped

    @classmethod
    def from_dict(cls, d: dict) -> "SelotParams":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def transport_subspace(hj, hr, k, wj=None, wr=None):
    nj, nr = hj.shape[0], hr.shape[0]
    mu_j, mu_r = wmean(hj, wj), wmean(hr, wr)
    mu_pool = (nj * mu_j + nr * mu_r) / (nj + nr)
    x = torch.cat([hj, hr]) - mu_pool
    if wj is not None or wr is not None:      # row i scaled by sqrt(n w_i): equal weights leave the rows unchanged
        scale = torch.cat([norm_weights(wj, nj, hj.device) * nj, norm_weights(wr, nr, hr.device) * nr]).sqrt()
        x = x * scale[:, None]
    p = pca_basis(x, k)
    return p, mu_pool


def ot_targets(yj, yr, eps, target="ot", wj=None, wr=None):
    m_j, s_j = mean_cov(yj, eps, wj)
    m_r, s_r = mean_cov(yr, eps, wr)
    a_k, b_k = gaussian_ot_map(m_j, s_j, m_r, s_r)
    if target in ("ot", "split"):
        delta = yj @ (a_k - torch.eye(a_k.shape[0], dtype=DTYPE, device=a_k.device)).T + b_k
    elif target == "constant":
        delta = (m_r - m_j).expand(yj.shape[0], -1).clone()
    else:
        raise ValueError(f"unknown target {target!r}")
    return delta, (a_k, b_k, m_j, s_j, m_r, s_r)


def span_basis(p, q, tol=1e-5):
    """orthonormal basis (columns) of span[P, Q]; directions of Q already in span(P) are dropped (m~ <= k + m)"""
    if q is None or q.shape[1] == 0:
        return p
    u, sv, _ = torch.linalg.svd(torch.cat([p, q], dim=1), full_matrices=False)
    return u[:, sv > tol * sv[0]].contiguous()


def selector_basis(hb, hr, hj, p, mu_pool, params: SelotParams):
    if params.selector == "y":
        return p, mu_pool
    h_all = torch.cat([hj, hr, hb])
    mu_all = h_all.mean(0)
    if params.selector == "full":
        return torch.eye(h_all.shape[1], dtype=DTYPE, device=h_all.device), mu_all
    if params.selector == "topm":
        return pca_basis(h_all - mu_all, params.m), mu_all
    if params.selector == "topm_p":
        q = pca_basis(h_all - mu_all, params.m) if params.m > 0 else None
        return span_basis(p, q, params.span_tol), mu_all
    raise ValueError(f"unknown selector {params.selector!r}")


def features(h, q, mu_all):
    return torch.cat([(h - mu_all) @ q, torch.ones(h.shape[0], 1, dtype=DTYPE, device=h.device)], dim=1)


def null_space_basis(psi_b, rel_tol, min_ratio):
    """Orthonormal basis (columns) of the small-eigenvalue eigenvectors of Psi_b^T Psi_b / n_b."""
    gram = sym(psi_b.T @ psi_b / psi_b.shape[0])
    evals, evecs = torch.linalg.eigh(gram)                         # ascending
    n_null = int((evals < rel_tol * evals.max()).sum())
    n_null = max(n_null, int(min_ratio * gram.shape[0]))
    return evecs[:, :n_null], evals


def shared_subspace(hb, hr, hj, m, wr=None, wj=None):
    """SElOT v6: top-m PCs of the three sets pooled with equal total weight per set (inside a set: its sample
    weights, uniform if None), centred on the weighted mean mu = (mu_b + mu_r + mu_j) / 3"""
    ws = [norm_weights(None, hb.shape[0], hb.device), norm_weights(wr, hr.shape[0], hr.device),
          norm_weights(wj, hj.shape[0], hj.device)]
    hs = [hb, hr, hj]
    mu = sum(w @ h for w, h in zip(ws, hs)) / 3
    x = torch.cat([(h - mu) * (w / 3).sqrt()[:, None] for w, h in zip(ws, hs)])   # rows scaled: x^T x = weighted cov
    return pca_basis(x, m), mu


def consistency_ratio(layer, h):
    """||g(h + g(h))|| / ||g(h)|| per row (paper v6 Sec. 3.3 'Consistency'), at alpha 1"""
    g = layer.displacement(h)
    return (layer.displacement(h + g).norm(dim=1) / g.norm(dim=1).clamp_min(1e-12))


def fit_selot_layer(hb, hr, hj, params: SelotParams, wr=None, wj=None, bases=None, aux=None):
    """Returns (LayerMap with U, V, b0 and extras {P, mu_pool}, report dict). wr, wj: optional sample weights.
    bases: optional ((P, mu_pool), (Q~, mu_all)) computed already (select_km); aux: a dict that receives the fit's
    pieces (P, mu_pool, Q, mu_all, M, A_k, b_k) for scoring held-out rows."""
    hb, hr, hj = as_f32(hb), as_f32(hr), as_f32(hj)
    nb, nr, nj = hb.shape[0], hr.shape[0], hj.shape[0]
    if params.selector == "shared" and not bases:       # SElOT v6: one subspace for the transport and the field
        q_sh, mu_sh = shared_subspace(hb, hr, hj, params.m, wr, wj)
        bases = ((q_sh, mu_sh), (q_sh, mu_sh))
    p, mu_pool = bases[0] if bases else transport_subspace(hj, hr, params.k, wj, wr)
    yj, yr = (hj - mu_pool) @ p, (hr - mu_pool) @ p
    delta, (a_k, b_k, m_j, s_j, m_r, s_r) = ot_targets(yj, yr, params.eps, params.target, wj, wr)
    omega_j, omega_r = norm_weights(wj, nj, hj.device), norm_weights(wr, nr, hr.device)   # 1/n_j, 1/n_r if None
    report = {"k": p.shape[1], **check_ot_map(a_k, b_k, m_j, s_j, m_r, s_r)}

    q, mu_all = bases[1] if bases else selector_basis(hb, hr, hj, p, mu_pool, params)
    report["selector_dim"] = q.shape[1]
    psi_j, psi_r, psi_b = features(hj, q, mu_all), features(hr, q, mu_all), features(hb, q, mu_all)
    k = p.shape[1]
    if params.variant == "soft":
        feats = torch.cat([psi_j, psi_b, psi_r])
        weights = torch.cat([omega_j, torch.full((nb,), params.beta / nb, device=hj.device),
                             params.beta_r * omega_r])
        solve = lambda t: weighted_ridge(
            feats, torch.cat([t, torch.zeros(nb + nr, k, dtype=DTYPE, device=hj.device)]), weights, params.gamma)
    elif params.variant == "hard":
        e_null, evals = null_space_basis(psi_b, params.null_rel_tol, params.min_null_ratio)
        report["hard_null_dim"] = e_null.shape[1]
        report["hard_feature_dim"] = psi_b.shape[1]
        if e_null.shape[1] == 0:
            solve = lambda t: torch.zeros(k, psi_b.shape[1], dtype=DTYPE, device=hj.device)
        else:
            # M = Z E^T (so M N_b = M exactly); ||M||_F = ||Z||_F because E has orthonormal columns.
            feats = torch.cat([psi_j, psi_r]) @ e_null
            weights = torch.cat([omega_j, params.beta_r * omega_r])
            solve = lambda t: weighted_ridge(
                feats, torch.cat([t, torch.zeros(nr, k, dtype=DTYPE, device=hj.device)]), weights,
                params.gamma) @ e_null.T
    else:
        raise ValueError(f"unknown variant {params.variant!r}")
    m_star = solve(delta)

    if aux is not None:
        aux.update(P=p, mu_pool=mu_pool, Q=q, mu_all=mu_all, M=m_star, A=a_k, b=b_k)

    def affine(m):
        """(V, b0) of P M psi(h) = P V^T h + b0"""
        w, c = m[:, :-1], m[:, -1]
        return (q @ w.T).contiguous(), p @ (c - w @ (q.T @ mu_all))
    v, b0 = affine(m_star)
    layer = LayerMap(U=p.contiguous(), V=v, b0=b0, extras={"P": p, "mu_pool": mu_pool})
    report.update(fit_diagnostics(layer, hb, hr, hj, delta, m_star, (psi_b, psi_r, psi_j), params, omega_j, omega_r))
    if params.target == "split":
        m_ind = solve(delta - (m_r - m_j))
        layer.extras["V_ind"], layer.extras["b0_ind"] = affine(m_ind)
        g, g_ind = layer.displacement(hj), layer.displacement_ind(hj)
        report["affine_form_rel_err_ind"] = float((g_ind - psi_j @ m_ind.T @ p.T).norm() / (g.norm() + 1e-12))
        report["g_ind_sq_jailbreak"] = float(omega_j @ (g_ind ** 2).sum(1))
        report["g_shared_sq_jailbreak"] = float(omega_j @ ((g - g_ind) ** 2).sum(1))
        report["g_shared_sq_benign"] = float(((layer.displacement(hb) - layer.displacement_ind(hb)) ** 2).sum(1).mean())
    if params.selector == "shared":                     # v6 diagnostic on the fitting jailbreaks (no D_j val split)
        cr = consistency_ratio(layer, hj)
        report["consistency_ratio_jailbreak_median"] = float(cr.median())
        report["consistency_ratio_jailbreak_mean"] = float(cr.mean())
    return layer, report


def fit_diagnostics(layer, hb, hr, hj, delta, m_star, psis, params, omega_j, omega_r):
    """Training-set numbers the fit report shows (all at alpha = 1); jailbreak / refused averages use the sample
    weights omega (uniform without weights)."""
    psi_b, psi_r, psi_j = psis
    p, mu_pool = layer.extras["P"], layer.extras["mu_pool"]
    g_b, g_r, g_j = (layer.displacement(h) for h in (hb, hr, hj))
    # The affine (U, V, b0) form must reproduce P M psi(h) exactly.
    form_err = max(float((g - (m_star @ psi.T).T @ p.T).norm() / (g.norm() + 1e-12))
                   for g, psi in ((g_b, psi_b), (g_r, psi_r), (g_j, psi_j)))
    mean_sq = lambda g, w=None: float((g ** 2).sum(1).mean() if w is None else w @ (g ** 2).sum(1))
    delta_sq = mean_sq(delta, omega_j)
    mu_j, mu_r = omega_j @ hj, omega_r @ hr
    gap_before = p.T @ (mu_r - mu_j)
    gap_after = p.T @ (mu_r - omega_j @ (hj + g_j))
    rep = {
        "affine_form_rel_err": form_err,
        "g_sq_benign": mean_sq(g_b), "g_sq_refused": mean_sq(g_r, omega_r), "g_sq_jailbreak": mean_sq(g_j, omega_j),
        "delta_sq_jailbreak": delta_sq,
        "fit_rel_residual_jailbreak": mean_sq((m_star @ psi_j.T).T - delta, omega_j) / max(delta_sq, 1e-30),
        # Mean transport of the final field (approximate when beta, gamma > 0): fraction of the in-subspace
        # jailbreak->refusal mean gap left after steering, plus the gap outside the subspace (never moved).
        "field_mean_gap_left": float(gap_after.norm() / gap_before.norm().clamp_min(1e-12)),
        "mean_gap_outside_subspace": float(((mu_r - mu_j) - p @ gap_before).norm()
                                           / (mu_r - mu_j).norm().clamp_min(1e-12)),
    }
    if params.variant == "soft" and params.beta > 0:
        # Proposition 2: (1/n_b) sum ||g(h_b)||^2 <= (1/beta) sum_j omega_j ||delta*_j||^2  (omega_j = 1/n_j unweighted)
        rep["prop2_lhs"] = rep["g_sq_benign"]
        rep["prop2_rhs"] = delta_sq / params.beta
        rep["prop2_holds"] = rep["prop2_lhs"] <= rep["prop2_rhs"] * (1 + 1e-4) + 1e-8
    return rep


def holdout_split(n, frac, seed, device):
    """(train index, held-out index) of n rows: a fixed random share `frac` held out (at least 1, at most n - 2)"""
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g).to(device)
    nh = min(max(1, int(round(frac * n))), n - 2)
    return perm[nh:], perm[:nh]


def heldout_objective(aux, params: SelotParams, hb, hr, hj):
    """objective (8) of a fitted field on held-out rows (uniform weights, no ridge term), its value at M = 0, and the
    m-curve numbers of Sec. 3.3: relative fit error on jailbreaks and mean squared benign displacement"""
    p, mu_pool, q, mu_all, m_star, a_k, b_k = (aux[x] for x in ("P", "mu_pool", "Q", "mu_all", "M", "A", "b"))
    yj = (hj - mu_pool) @ p
    eye = torch.eye(a_k.shape[0], dtype=DTYPE, device=a_k.device)
    if params.target not in ("ot", "split"):          # split: the total map (alpha 1), i.e. the same choice as ot
        raise ValueError("select_km: only the OT target (method.target: ot or split)")
    delta = yj @ (a_k - eye).T + b_k
    out_j, out_b, out_r = ((m_star @ features(h, q, mu_all).T).T for h in (hj, hb, hr))
    fit = float(((out_j - delta) ** 2).sum(1).mean())
    gb, gr = float((out_b ** 2).sum(1).mean()), float((out_r ** 2).sum(1).mean())
    d0 = float((delta ** 2).sum(1).mean())
    obj = fit + params.beta * gb + params.beta_r * gr
    return {"objective": obj, "objective_m0": d0, "objective_rel": obj / max(d0, 1e-30),
            "fit_rel_err_jailbreak": (fit / max(d0, 1e-30)) ** 0.5, "g_sq_benign": gb, "g_sq_refused": gr}


def select_km(hb, hr, hj, params: SelotParams, k_grid, m_grid, frac=0.2, seed=0, wr=None, wj=None):
    """SElOT v5 (Sec. 3.3): (k, m) chosen without generation by objective (8) on held-out rows, relative to M = 0
    (comparable across k); ties (equal to 1e-9) go to the smaller m, then the smaller k. Returns (k, m, table)."""
    hb, hr, hj = as_f32(hb), as_f32(hr), as_f32(hj)
    dev = hj.device
    (tb, vb), (tr, vr), (tj, vj) = (holdout_split(h.shape[0], frac, seed + i, dev) for i, h in enumerate((hb, hr, hj)))
    sub = lambda w, idx: None if w is None else torch.as_tensor(w).to(dev)[idx]
    wr_t, wj_t = sub(wr, tr), sub(wj, tj)
    hb_t, hr_t, hj_t = hb[tb], hr[tr], hj[tj]
    kmax, mmax = max(k_grid), max(m_grid)
    p_all, mu_pool = transport_subspace(hj_t, hr_t, kmax, wj_t, wr_t)
    h_all = torch.cat([hj_t, hr_t, hb_t])
    mu_all = h_all.mean(0)
    q_all = pca_basis(h_all - mu_all, mmax) if mmax > 0 else None
    table = []
    for k in k_grid:
        p = p_all[:, :k]
        for m in m_grid:
            prm = SelotParams(**{**params.__dict__, "k": int(k), "m": int(m)})
            qt = span_basis(p, None if m == 0 else q_all[:, :m], prm.span_tol)
            aux = {}
            _, rep = fit_selot_layer(hb_t, hr_t, hj_t, prm, wr_t, wj_t, bases=((p, mu_pool), (qt, mu_all)), aux=aux)
            held = heldout_objective(aux, prm, hb[vb], hr[vr], hj[vj])
            table.append({"k": int(k), "m": int(m), "selector_dim": qt.shape[1], **held,
                          "train_g_sq_benign": rep["g_sq_benign"],
                          "train_fit_rel_err_jailbreak": rep["fit_rel_residual_jailbreak"] ** 0.5})
    best = min(table, key=lambda r: (round(r["objective_rel"], 9), r["m"], r["k"]))
    return best["k"], best["m"], {"holdout": frac, "seed": seed, "n_heldout": {"benign": len(vb), "refused": len(vr),
                                  "jailbreak": len(vj)}, "table": table, "chosen": {"k": best["k"], "m": best["m"]}}


def fit_selot_map(method: dict, acts: dict, layers, device=None, weights=None) -> tuple:
    """Fit SElOT (v5) per-layer affine maps from stored last-token activations.

    Returns (AffineMap, {layer: report}).
    """
    from selot.affine_map import AffineMap

    weights = weights or {}
    wr, wj = weights.get("refused"), weights.get("jailbreak")
    name = method.get("name", "selot")
    if name != "selot":
        raise ValueError(f"Unsupported method {name!r}; this release implements SElOT ('selot') only.")
    layer_maps, reports = {}, {}
    hidden = None
    for layer in layers:
        hb, hr, hj = (acts[s][layer].to(device=device, dtype=DTYPE) if s in acts else None
                      for s in ("benign", "refused", "jailbreak"))
        params = SelotParams.from_dict(method)
        sel = None
        if method.get("select_km"):
            k, m, sel = select_km(hb, hr, hj, params, [int(x) for x in method["k_grid"]],
                                  [int(x) for x in method["m_grid"]], float(method.get("holdout", 0.2)),
                                  int(method.get("holdout_seed", 0)), wr, wj)
            params = SelotParams(**{**params.__dict__, "k": k, "m": m})
        lm, rep = fit_selot_layer(hb, hr, hj, params, wr, wj)
        if sel:
            rep["km_select"] = sel
            rep["m"] = params.m
        layer_maps[int(layer)] = lm.to("cpu")
        reports[int(layer)] = rep
        hidden = int(hb.shape[1]) if hb is not None else int(hj.shape[1])
    return AffineMap(layers=layer_maps, method=name, hidden_size=hidden, meta={"method": method}), reports
