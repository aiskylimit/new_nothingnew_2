"""method.target: split = the "ot" map whose individual part (A_k - I)(y - m_j) is applied at most once: alpha > 1 scales
the shared shift m_r - m_j only."""

import pytest
import torch

from selot.affine_map import AffineMap
from selot.selot_fit import SelotParams, fit_selot_layer, fit_selot_map, select_km
from selot.steering import Steerer, capture_layer_inputs
from test_steer_hook import H, Toy, run_clean


def sets(d=24, seed=0, n=(400, 200, 220)):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)
    hb = rnd(n[0], d) @ (torch.eye(d) + 0.2 * rnd(d, d))
    hr = 0.6 * rnd(n[1], d) + 1.5 * rnd(d)
    hj = rnd(n[2], d) @ (1.3 * torch.eye(d) + 0.1 * rnd(d, d)) + 1.5 * rnd(d)
    return hb, hr, hj


def fit(target, data, **kw):
    prm = {"k": 3, "m": 8, "beta": 50.0, "selector": "topm_p", **kw}
    return fit_selot_layer(*data, SelotParams(target=target, **prm))


@pytest.mark.parametrize("kw", [{}, {"selector": "topm"}, {"selector": "shared", "m": 6},
                                {"variant": "hard", "selector": "full", "null_rel_tol": 0.5}])
def test_split_is_ot_up_to_alpha_1_and_scales_only_the_shared_part_above(kw):
    data = sets()
    x = torch.cat(data)
    ot, rep_ot = fit("ot", data, **kw)
    sp, rep = fit("split", data, **kw)
    const, _ = fit("constant", data, **kw)                    # target m_r - m_j for every jailbreak = g_shared
    for t in ("U", "V", "b0"):
        assert torch.equal(getattr(ot, t), getattr(sp, t))
    assert not ot.split and sp.split
    assert {k: rep[k] for k in rep_ot} == rep_ot              # same checks and numbers, plus the split ones
    assert rep["affine_form_rel_err_ind"] < 1e-3
    for a in (0.0, 0.3, 1.0):
        assert torch.equal(sp.apply(x, a), ot.apply(x, a))
    shared, ind = const.displacement(x), sp.displacement_ind(x)
    assert shared.norm() > 0 and ind.norm() > 0
    assert torch.allclose(shared + ind, ot.displacement(x), atol=2e-3)
    for a in (1.5, 5.0):
        assert torch.allclose(sp.step(x, a), a * shared + ind, atol=2e-3 * a)
        assert not torch.allclose(sp.step(x, a), ot.step(x, a), atol=1e-2)
        m, b = sp.dense(a, x.shape[1])
        assert torch.allclose(x @ m.T + b, sp.apply(x, a), atol=1e-3)


def test_split_save_load_and_select_km(tmp_path):
    hb, hr, hj = sets()
    acts = {"benign": {2: hb}, "refused": {2: hr}, "jailbreak": {2: hj}}
    method = {"name": "selot", "selector": "topm_p", "beta": 50.0, "select_km": True, "k_grid": [2, 3], "m_grid": [4, 8]}
    amap, reps = fit_selot_map({**method, "target": "split"}, acts, [2])
    assert reps[2]["km_select"] == fit_selot_map({**method, "target": "ot"}, acts, [2])[1][2]["km_select"]
    amap.save(tmp_path / "m.pt")
    new = AffineMap.load(tmp_path / "m.pt").layers[2]
    assert new.split
    for a in (0.5, 4.0):
        assert torch.equal(new.apply(hj, a), amap.layers[2].apply(hj, a))
    with pytest.raises(ValueError, match="select_km"):
        select_km(hb, hr, hj, SelotParams(target="constant"), [2], [4])


@torch.no_grad()
@pytest.mark.parametrize("positions", ["alphasteer", "prompt", "all", "last"])
def test_split_step_in_the_hook(positions):
    sp, _ = fit("split", sets(d=H), k=2, m=4)
    model, h, a, n = Toy(), torch.randn(3, 6, H), 3.0, 6
    clean = run_clean(model, h)[1]
    with Steerer(model, AffineMap("selot", H, {1: sp}), positions=positions) as s, s.prompt(n):
        s.set_alpha(a)
        with capture_layer_inputs(model, [1]) as store:
            model(h)
    step = lambda x: a * (sp.displacement(x) - sp.displacement_ind(x)) + sp.displacement_ind(x)
    want = {"alphasteer": lambda: clean + step(clean[:, -1:]), "prompt": lambda: clean + step(clean),
            "all": lambda: clean + step(clean),
            "last": lambda: torch.cat([clean[:, :-1], clean[:, -1:] + step(clean[:, -1:])], 1)}[positions]()
    assert torch.allclose(store[1], want, atol=1e-4)


def test_overshoot_at_large_alpha():
    """beta = beta_r = 0, gamma ~ 0: the field is delta* on the jailbreaks, so along an eigenvector of A_k (eigenvalue
    lam) the deviation from the mean becomes 1 - alpha (1 - lam) times itself with ot, lam times with split; both move
    the mean by alpha (m_r - m_j)"""
    data = sets(seed=3, n=(300, 4000, 4000))
    hj, alpha = data[2], 5.0
    kw = dict(k=3, m=8, beta=0.0, beta_r=0.0, gamma=1e-7, selector="topm_p")
    aux = {}
    ot, _ = fit_selot_layer(*data, SelotParams(target="ot", **kw), aux=aux)
    sp, _ = fit("split", data, **kw)
    lam, vec = torch.linalg.eigh(aux["A"])
    assert (lam < 0.8).any()                                  # the refused set is tighter: a contraction
    proj = aux["P"] @ vec
    dev = lambda h: (h - h.mean(0)) @ proj
    before = dev(hj)
    assert torch.allclose(dev(ot.apply(hj, alpha)), before * (1 - alpha * (1 - lam)), atol=2e-2)
    assert torch.allclose(dev(sp.apply(hj, alpha)), before * lam, atol=2e-2)
    shift = alpha * (data[1].mean(0) - hj.mean(0)) @ proj
    for m in (ot, sp):
        assert torch.allclose((m.apply(hj, alpha).mean(0) - hj.mean(0)) @ proj, shift, atol=2e-2)
