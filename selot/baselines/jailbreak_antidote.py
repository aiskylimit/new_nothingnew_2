"""Jailbreak Antidote (Shen et al., ICLR 2025, arXiv 2410.02298) as the PAPER describes it, refit on SElOT's fit sets
(user 2026-12-05: follow the original paper, not AlphaSteer's re-run; the authors released no code). Eq. 7:
h' = h + alpha (d_safe (.) m) at the LAST token of the prompt, at every layer of the set L, prefill only (the paper
edits the prompt's last-token state, "the model continues processing"; nothing says generated tokens are edited).
L is not listed in the paper: every decoder layer here, except a layer whose last-token activations do not vary
across prompts (layer 0: the chat template's last token embedding; no direction to find, user 2026-12-08). Here: an AffineMap with b0 = d_safe (.) m at every layer,
steered with steer.positions = last, strength = alpha (the paper's range for Llama-3.1-8B-it: [-0.8, 0.6], Table A.2;
alpha > 0 = safer). (Surgical: selot/surgical.py, the authors' code.)

ja        (Jailbreak Antidote, Shen et al., ICLR 2025; no released code): per layer, the first principal component of
          the pooled last-token activations of benign and harmful prompts (covariance around the pooled mean,
          Eqs. 1-5), oriented so that harmful prompts project higher (the sign of an eigenvector is arbitrary; the
          paper: positive alpha = safer), unit norm, and only the top k% of its dimensions by |d| kept (Eq. 6, k = 5%
          in the paper; AlphaSteer's released JA vectors are dense: k = 100). Harmful = D_r, benign = D_b (source
          proportions), the same number of each (the paper: no jailbreak prompt in the direction).
"""

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from selot.affine_map import AffineMap, LayerMap

DEFAULTS = {
    "ja": {"n_per_class": 0, "top_k_pct": 5.0, "seed": 0, "batch_size": 32},   # n_per_class 0: |D_r|
}
METHODS = tuple(DEFAULTS)


def params(method: dict) -> dict:
    return {**DEFAULTS[method["name"]], **{k: v for k, v in method.items() if k in DEFAULTS[method["name"]]}}


def pca_direction(harmful: torch.Tensor, benign: torch.Tensor) -> torch.Tensor:
    """unit first principal component of the pooled rows (n x d), oriented toward the harmful mean"""
    h = torch.cat([harmful, benign]).double()
    hc = h - h.mean(0)
    # top right singular vector of the centered data = top eigenvector of its covariance
    _, _, vt = torch.linalg.svd(hc, full_matrices=False)
    d = vt[0]
    if (harmful.double().mean(0) - benign.double().mean(0)) @ d < 0:
        d = -d
    return (d / d.norm()).float()


def degenerate_layer(harmful: torch.Tensor, benign: torch.Tensor, rel: float = 1e-8) -> bool:
    """the pooled last-token activations do not vary (e.g. the input of layer 0 = the embedding of the chat template's
    last token, the same for every prompt): PCA has nothing to find, its first component is an arbitrary axis"""
    h = torch.cat([harmful, benign]).double()
    return float((h - h.mean(0)).pow(2).sum(1).mean()) <= rel * float(h.pow(2).sum(1).mean())


def sparsify(d: torch.Tensor, top_k_pct: float) -> torch.Tensor:
    """Eq. 6: keep the top k% dimensions by |d| (at least one), zero the others"""
    if top_k_pct >= 100:
        return d.clone()
    k = max(1, int(round(d.numel() * top_k_pct / 100.0)))
    keep = torch.zeros_like(d, dtype=torch.bool)
    keep[d.abs().topk(k).indices] = True
    return torch.where(keep, d, torch.zeros_like(d))


def fit_released_vector(cfg: dict, paths: dict, log) -> AffineMap:
    """surgical_as / ja_as: AlphaSteer's released per-layer vectors as an AffineMap with b0 = v_l at every layer, as
    released. The file gives no sign (a PCA direction's sign is arbitrary; AlphaSteer's repo has no strength for them):
    alpha is tuned over both signs on val (linh/run.sh grids), user 2026-12-11. The harmful-benign gap along v is
    logged only (the 2026-12-10 majority-vote flip read it at the extracted layers only and steered JA the wrong way
    on Qwen: val DSR 83.6 -> 0 as alpha grew)"""
    import pickle
    from selot.config import resolve_path
    method, tag = cfg["method"], cfg["model"].get("tag")
    files = method.get("vector_file") or {}
    if tag not in files:
        raise SystemExit(f"{method['name']}: no vector_file for model {tag}")
    v = torch.tensor(np.asarray(pickle.load(open(resolve_path(files[tag]), "rb")), dtype=np.float32))
    votes = []
    acts_dir = Path(paths["acts"])
    if (acts_dir / "refused.pt").exists() and (acts_dir / "benign.pt").exists():
        load = lambda n: torch.load(str(acts_dir / f"{n}.pt"), map_location="cpu", weights_only=False, mmap=True)["acts"]
        ha, ba = load("refused"), load("benign")
        for l in sorted(set(ha) & set(ba)):
            if l < v.shape[0]:
                votes.append(float((ha[l].float().mean(0) - ba[l].float().mean(0)) @ v[l]))
    sign = 1.0
    log.info("%s: %s, %d layers, norms %.3g..%.3g; harmful-benign gap along v positive on %d of %d extracted layers "
             "(logged only: the sign comes from the alpha grid)", method["name"], files[tag], v.shape[0],
             float(v.norm(dim=1).min()), float(v.norm(dim=1).max()), sum(x > 0 for x in votes), len(votes))
    v = sign * v
    meta = {"method": method["name"], "file": files[tag], "sign": sign, "gap_along_v": [round(x, 3) for x in votes]}
    amap = AffineMap(method["name"], v.shape[1], {l: LayerMap(b0=v[l].contiguous()) for l in range(v.shape[0])}, meta)
    Path(paths["map"]).parent.mkdir(parents=True, exist_ok=True)
    amap.save(paths["map"])
    return amap


def fit_vector_baseline(cfg: dict, paths: dict, log) -> AffineMap:
    from selot.activations import extract_last_token, load_model
    from baselines.cast import proportional_sample
    from selot.fit_data import fit_records
    from selot.steering import decoder_layers
    method = cfg["method"]
    name = method["name"]
    p = params(method)
    model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
    layers = list(range(len(decoder_layers(model))))
    bs = int(p["batch_size"])
    harmful = fit_records(cfg, paths, "refused", "train")
    benign = fit_records(cfg, paths, "benign", "train")
    meta = {"method": name, "params": p}
    if name == "ja":
        n = int(p["n_per_class"]) or len(harmful)
        g = np.random.default_rng(int(p["seed"]))
        hrec = [harmful[i] for i in sorted(g.choice(len(harmful), min(n, len(harmful)), replace=False))]
        brec = proportional_sample(benign, len(hrec), int(p["seed"]))
        log.info("ja: %d harmful (D_r), %d benign (D_b); top %.3g%% dims", len(hrec), len(brec), p["top_k_pct"])
        ha = extract_last_token(model, tok, [r["prompt"] for r in hrec], layers, bs)
        ba = extract_last_token(model, tok, [r["prompt"] for r in brec], layers, bs)
        dirs = [pca_direction(ha[l], ba[l]) for l in layers]
        # user 2026-12-08: no vector where the activations do not vary (Llama layer 0: a one-hot axis of norm 1 added
        # to an embedding of norm 0.43, harmful-benign gap 0) - the paper leaves the layer set open
        skip = [l for l in layers if degenerate_layer(ha[l], ba[l])]
        if skip:
            log.info("ja: layers %s skipped (last-token activations do not vary across prompts)", skip)
        v = torch.stack([torch.zeros_like(d) if l in skip else sparsify(d, float(p["top_k_pct"]))
                         for l, d in zip(layers, dirs)])
        meta.update({"n": {"harmful": len(hrec), "benign": len(brec)}, "skipped_layers": skip,
                     "kept_dims": [int((x != 0).sum()) for x in v],
                     "gap_along_d": [round(float((ha[l].mean(0) - ba[l].mean(0)) @ dirs[i]), 4)
                                     for i, l in enumerate(layers)]})
    else:
        raise ValueError(f"not a vector baseline: {name}")
    amap = AffineMap(name, v.shape[1], {l: LayerMap(b0=v[i].contiguous()) for i, l in enumerate(layers)}, meta)
    Path(paths["map"]).parent.mkdir(parents=True, exist_ok=True)
    amap.save(paths["map"])
    return amap
