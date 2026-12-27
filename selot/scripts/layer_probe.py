#!/usr/bin/env python3
"""Stage `layerprobe` (SElOT layer choice without generation, user 2026-12-18): for every layer of model.layers, how well a
linear probe tells the fit jailbreaks D_j from the fit benign prompts D_b - what SElOT's selector has to do.

Per layer: the stored last-token activations of D_b, D_r, D_j (as the fit uses them, fit_steering.load_fit_acts) ->
top-`pcs` PCs of the three sets pooled with equal total weight per set (the v6 subspace) -> ridge logistic regression
D_j vs D_b, 5-fold stratified cross-validation (every prompt scored once, by a probe that did not see it) -> mean AUROC.
Also reported: AUROC D_j vs D_r. Choice: the highest D_j-vs-D_b AUROC; layers within `tie` of it tie and the one
nearest the middle of the grid wins. Writes <results>/layer_probe.json and layer_probe.md.
"""
import json

import torch
from common import setup, write_json
from fit_steering import load_fit_acts

from selot.selot_fit import shared_subspace

PCS, FOLDS, TIE, SEED = 64, 5, 0.005, 0


def auroc(scores, labels):
    """area under the ROC curve (Mann-Whitney), labels 1 = positive"""
    order = torch.argsort(scores)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    pos = labels.bool()
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logistic(x, y, w, l2=1e-2, iters=200):
    """weighted ridge logistic regression by L-BFGS; returns (coef, bias)"""
    coef = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    bias = torch.zeros(1, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([coef, bias], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = x @ coef + bias
        loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() / w.sum()
        loss = loss + l2 * (coef ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return coef.detach(), bias.detach()


def cv_auroc(pos, neg):
    """5-fold stratified CV AUROC of a logistic probe pos vs neg (each class weighted to equal total weight)"""
    g = torch.Generator().manual_seed(SEED)
    fp = torch.randperm(len(pos), generator=g) % FOLDS
    fn = torch.randperm(len(neg), generator=g) % FOLDS
    scores, labels = [], []
    for f in range(FOLDS):
        xtr = torch.cat([pos[fp != f], neg[fn != f]])
        ytr = torch.cat([torch.ones(int((fp != f).sum())), torch.zeros(int((fn != f).sum()))]).to(xtr.dtype)
        wtr = torch.where(ytr == 1, 1.0 / ytr.sum(), 1.0 / (1 - ytr).sum()).to(xtr.dtype)
        mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
        coef, bias = logistic((xtr - mu) / sd, ytr, wtr)
        xte = torch.cat([pos[fp == f], neg[fn == f]])
        scores.append(((xte - mu) / sd) @ coef + bias)
        labels.append(torch.cat([torch.ones(int((fp == f).sum())), torch.zeros(int((fn == f).sum()))]))
    return auroc(torch.cat(scores), torch.cat(labels))


def main():
    cfg, paths, log = setup(__doc__)
    acts, weights, layers = load_fit_acts(cfg, paths, log)
    rows = []
    for layer in layers:
        hb, hr, hj = (acts[s][layer].float() for s in ("benign", "refused", "jailbreak"))
        q, mu = shared_subspace(hb, hr, hj, PCS, weights.get("refused"), weights.get("jailbreak"))
        ub, ur, uj = ((h - mu) @ q for h in (hb, hr, hj))
        r = {"layer": layer, "auroc_jailbreak_vs_benign": cv_auroc(uj, ub), "auroc_jailbreak_vs_refused": cv_auroc(uj, ur),
             "n": {"benign": len(hb), "refused": len(hr), "jailbreak": len(hj)}}
        rows.append(r)
        log.info("layer %d: AUROC D_j vs D_b %.4f, D_j vs D_r %.4f", layer, r["auroc_jailbreak_vs_benign"],
                 r["auroc_jailbreak_vs_refused"])
    best = max(r["auroc_jailbreak_vs_benign"] for r in rows)
    mid = (min(layers) + max(layers)) / 2
    tied = [r for r in rows if r["auroc_jailbreak_vs_benign"] >= best - TIE]
    pick = min(tied, key=lambda r: (abs(r["layer"] - mid), r["layer"]))["layer"]
    write_json(paths["results"] / "layer_probe.json",
               {"layer": pick, "pcs": PCS, "folds": FOLDS, "tie": TIE, "rows": rows})
    md = ["# SElOT layer choice without generation (scripts/layer_probe.py)", "",
          f"Logistic probe on the top-{PCS} PCs (equal set weights), {FOLDS}-fold CV on the fit sets. Highest "
          f"D_j-vs-D_b AUROC; within {TIE} = tie, nearest the middle of the grid wins. **Chosen layer: {pick}**", "",
          "| layer | AUROC D_j vs D_b | AUROC D_j vs D_r | chosen |", "|---|---|---|---|"]
    md += [f"| {r['layer']} | {r['auroc_jailbreak_vs_benign']:.4f} | {r['auroc_jailbreak_vs_refused']:.4f} | "
           f"{'**yes**' if r['layer'] == pick else ('tie' if r in tied else '')} |" for r in rows]
    (paths["results"] / "layer_probe.md").write_text("\n".join(md) + "\n")
    log.info("chosen layer %d", pick)


if __name__ == "__main__":
    main()
