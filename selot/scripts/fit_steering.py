#!/usr/bin/env python3
"""Stage `fit`: fit the configured method's affine map at every layer, check it numerically, save it.

Writes <work_dir>/maps/<run_id>/map.pt and <results_dir>/fit_report.json. Exits non-zero when an exact
identity fails (OT mean/covariance transport, affine form == P M psi(h), lifted mean, Proposition 2).
"""

import json

from common import setup, write_json

import torch

from selot.fit_data import BEHAVIOUR_KEEP, behaviour_filter, behaviour_keep_mask, benign_exclude, benign_keep_mask, fit_records
from selot.selot_fit import fit_selot_map

# Identities that hold exactly up to float32 round-off; anything above these tolerances is a bug.
CHECKS = {
    "ot_mean_rel_err": 1e-3,        # A_k m_j + b_k = m_r
    "ot_cov_rel_err": 1e-2,         # A_k S_j A_k = S_r
    "affine_form_rel_err": 1e-3,    # U V^T h + b0 = P M psi(h)
    "affine_form_rel_err_ind": 1e-3,  # target split: the same for the individual part (relative to ||g||)
}


def check(reports):
    failures = []
    for layer, rep in reports.items():
        for key, tol in CHECKS.items():
            if key in rep and not rep[key] <= tol:
                failures.append(f"layer {layer}: {key}={rep[key]:.3g} > {tol}")
        if rep.get("prop2_holds") is False:
            failures.append(f"layer {layer}: Proposition 2 violated ({rep['prop2_lhs']:.4g} > {rep['prop2_rhs']:.4g})")
    return failures


def load_fit_acts(cfg, paths, log):
    """the stored last-token activations of the fit sets as the fit uses them: ({set: {layer: n x d}}, {set: weights},
    layers) - benign exclusions and the behaviour filter applied, layers = model.layers (if set) of the extracted ones"""
    acts, weights = {}, {}
    for name in ("benign", "refused", "jailbreak"):
        f = paths["acts"] / f"{name}.pt"
        if f.exists():
            saved = torch.load(f, map_location="cpu", weights_only=False)
            acts[name] = saved["acts"]
            if name != "benign" and saved.get("weights") is not None and not bool((saved["weights"] == 1).all()):
                weights[name] = saved["weights"]
    if not acts:
        raise SystemExit(f"no activations under {paths['acts']}: run the extract stage first")
    if "benign" in acts and benign_exclude(cfg):
        # D_b without the excluded sources (every method but AlphaSteer, selot.fit_data.BENIGN_EXCLUDE); the stored
        # activations follow the rows of fitsets/benign.jsonl (extract stage, all_benign)
        rows = fit_records(cfg, paths, "benign", "train", all_benign=True)
        keep = torch.tensor(benign_keep_mask(cfg, rows))
        n = next(iter(acts["benign"].values())).shape[0]
        if n != len(rows):
            raise SystemExit(f"benign activations ({n} rows) do not match {len(rows)} fit rows: run extract again")
        acts["benign"] = {l: a[keep] for l, a in acts["benign"].items()}
        log.info("D_b without %s: %d of %d prompts", list(benign_exclude(cfg)), int(keep.sum()), n)
    if behaviour_filter(cfg):
        # SElOT: D_r = refused vanilla harmful, D_j = jailbreaks the model does not refuse (selot.fit_data.BEHAVIOUR_KEEP)
        for name in BEHAVIOUR_KEEP:
            if name not in acts:
                continue
            rows = fit_records(cfg, paths, name, "train")
            keep = torch.tensor(behaviour_keep_mask(paths["behavior"], name, rows))
            n = next(iter(acts[name].values())).shape[0]
            if n != len(rows):
                raise SystemExit(f"{name} activations ({n} rows) do not match {len(rows)} fit rows: run extract again")
            if int(keep.sum()) < 2:
                raise SystemExit(f"behaviour filter: only {int(keep.sum())} {name} prompts kept")
            acts[name] = {l: a[keep] for l, a in acts[name].items()}
            if name in weights:
                weights[name] = weights[name][keep]
            log.info("behaviour filter %s: %d of %d prompts (refused=%s)", name, int(keep.sum()), n, BEHAVIOUR_KEEP[name])
    layers = json.loads((paths["acts"] / "layers.json").read_text())["layers"]
    if cfg["model"].get("layers"):
        absent = sorted(set(cfg["model"]["layers"]) - set(layers))
        if absent:
            raise SystemExit(f"model.layers {absent} have no activations under {paths['acts']} (extracted: {layers}): "
                             "run the extract stage at these layers")
        layers = [l for l in layers if l in set(cfg["model"]["layers"])]
    return acts, weights, layers


def main():
    cfg, paths, log = setup(__doc__)
    method = cfg["method"]
    if method["name"] != "selot":
        from baselines import fit_baseline
        fit_baseline(cfg, paths, log, load_fit_acts, write_json)
        return
    acts, weights, layers = load_fit_acts(cfg, paths, log)
    log.info("fit %s at layers %s (sizes: %s; topic-weighted: %s)", method["name"], layers,
             {k: tuple(v[layers[0]].shape) for k, v in acts.items()}, sorted(weights))
    amap, reports = fit_selot_map(method, acts, layers, device=cfg.get("fit_device", cfg["device"]), weights=weights)
    paths["map"].parent.mkdir(parents=True, exist_ok=True)
    amap.save(paths["map"])
    failures = check(reports)
    write_json(paths["results"] / "fit_report.json",
               {"method": method, "layers": layers, "map": str(paths["map"]), "checks": CHECKS,
                "failures": failures, "per_layer": reports})
    for layer, rep in reports.items():
        log.info("layer %d: %s", layer, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rep.items()
                                         if k != "km_select"})
        if "km_select" in rep:                           # SElOT v5: the held-out (k, m) table, best first
            for r in sorted(rep["km_select"]["table"], key=lambda r: r["objective_rel"])[:8]:
                log.info("  k %d m %d (dim %d): held-out objective / M=0 %.4f, fit err %.3f, benign g^2 %.4g "
                         "(train %.4g)", r["k"], r["m"], r["selector_dim"], r["objective_rel"],
                         r["fit_rel_err_jailbreak"], r["g_sq_benign"], r["train_g_sq_benign"])
            log.info("  chosen %s", rep["km_select"]["chosen"])
    if failures:
        raise SystemExit("numerical checks FAILED:\n  " + "\n  ".join(failures))
    log.info("saved %s; all numerical checks passed", paths["map"])


if __name__ == "__main__":
    main()
