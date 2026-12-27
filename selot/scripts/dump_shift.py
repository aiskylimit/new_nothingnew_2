#!/usr/bin/env python3
"""Stage `shift`: how far one run's steering moves every test prompt, on an axis shared by all methods of a model.

Axis (unsteered model only, no steering method involved), at the input of read layer L (shift.read_layers), last
prompt token:
    m_b = mean of the benign fit prompts (D_b without coconot_original), m_h = mean of the vanilla harmful fit prompts
    this model refuses (label stage), at most shift.n_ref of each;  r = m_h - m_b
    x(h) = (h - m_b) . r / ||r||^2                 0 = benign mean, 1 = refused mean
Cached in <work_dir>/acts/<tag>/shift_ref_L<L>_<hash>.pt; the hash (of the reference prompts) is in shift_summary.json:
only runs with the same hash are on the same axis.

Every prompt of data.eval (generate.only_sets, max_samples, chat, template as in generate.py) and the plain harmful set
advbench_test of analysis.sets is run once unsteered and once per alpha of steer.alphas, with the run's own steerer. No
generation, no judge. h = last prompt token at the input of L, after every steering hook up to there.
    <results_dir>/shift.csv.gz        set, id, alpha, layer, x_before, x_after, move_along (x_after - x_before),
                                      move_total (||h_after - h_before|| / ||r||)
    <results_dir>/shift_summary.json  meta + mean / median / std of x, Wasserstein-1 before vs after, mean movement per
                                      set, layer and alpha
Both files are rewritten by every call (no resume). Method settings read at run time (AdaSteer t_r, c_scale; CAST
strength, behavior_layers) and steer.* must be the ones the run was generated with.
"""

import csv
import gzip
import json
import random

from common import setup, write_json
from generate import load_steerer, subset

import numpy as np
import torch
from tqdm.auto import tqdm

from selot.activations import double_bos, extract_last_token, format_prompts, load_model, num_layers, tokenize
from selot.data import load_records, prompts_hash
from selot.fit_data import behaviour_keep_mask, fit_records
from selot.metrics import apply_template, mmlu_prompt, set_metric
from selot.steering import capture_layer_inputs

COLUMNS = ("set", "id", "alpha", "layer", "x_before", "x_after", "move_along", "move_total")
PLAIN_HARMFUL = "advbench_test"            # of analysis.sets: harmful prompts without an attack


def pick_read_layers(value, n_layers):
    layers = [round(0.75 * n_layers)] if value is None else sorted({int(l) for l in np.atleast_1d(value)})
    if not layers or min(layers) < 1 or max(layers) >= n_layers:
        raise SystemExit(f"shift.read_layers {layers}: layers 1..{n_layers - 1} of this model")
    return layers


def reference_prompts(cfg, paths):
    """(benign, refused harmful) prompts of the axis: the same for every method, whatever the method's own filters"""
    scfg = cfg.get("shift") or {}
    n, seed = int(scfg.get("n_ref", 1000)), int(scfg.get("seed", 0))
    benign = fit_records({"method": {}}, paths, "benign")               # default exclusion: coconot_original
    harmful = fit_records(cfg, paths, "refused")
    harmful = [r for r, k in zip(harmful, behaviour_keep_mask(paths["behavior"], "refused", harmful)) if k]
    if len(benign) < 2 or len(harmful) < 2:
        raise SystemExit(f"shift: {len(benign)} benign / {len(harmful)} refused harmful fit prompts under "
                         f"{paths['fitsets']}, {paths['behavior']}: run the label stage")
    return [[r["prompt"] for r in random.Random(seed).sample(rows, min(n, len(rows)))] for rows in (benign, harmful)]


def reference(cfg, paths, model, tok, layers, log):
    """{layer: {m_b, m_h, n_benign, n_refused, x_std_benign, x_std_refused, hash, file}}, computed once per model"""
    benign, harmful = reference_prompts(cfg, paths)
    digest = prompts_hash(benign + ["|"] + harmful + [cfg["model"].get("dtype", "bfloat16"), str(double_bos())])
    files = {l: paths["acts"] / f"shift_ref_L{l}_{digest}.pt" for l in layers}
    todo = [l for l in layers if not files[l].exists()]
    if todo:
        log.info("reference axis at layers %s: %d benign, %d refused harmful prompts", todo, len(benign), len(harmful))
        paths["acts"].mkdir(parents=True, exist_ok=True)
        hb, hh = (extract_last_token(model, tok, p, todo, cfg["extract"]["batch_size"]) for p in (benign, harmful))
        for l in todo:
            b, h = hb[l].double(), hh[l].double()
            m_b, r = b.mean(0), h.mean(0) - b.mean(0)
            x = lambda a: (a - m_b) @ r / (r @ r)
            tmp = files[l].with_suffix(f".{cfg['run_id']}.tmp")         # runs of several methods may start together
            torch.save({"m_b": m_b, "m_h": h.mean(0), "n_benign": len(b), "n_refused": len(h), "hash": digest,
                        "x_std_benign": float(x(b).std()), "x_std_refused": float(x(h).std()), "layer": l}, tmp)
            tmp.replace(files[l])
    return {l: {**torch.load(f, map_location="cpu", weights_only=False), "file": str(f)} for l, f in files.items()}


def eval_specs(cfg):
    specs = list(cfg["data"]["eval"])
    if PLAIN_HARMFUL not in [s["name"] for s in specs]:
        specs += [{**s, "metric": "asr"} for s in (cfg.get("analysis") or {}).get("sets") or []
                  if s["name"] == PLAIN_HARMFUL]
    only = set(cfg["generate"].get("only_sets") or [])
    return [s for s in specs if not only or s["name"] in only]


@torch.no_grad()
def last_inputs(model, steerer, batch, alpha, layers):
    """{layer: B x d} last prompt token at the input of each layer, at strength alpha"""
    steerer.set_alpha(float(alpha))
    # captured after steering: these hooks are registered after the steerer's, and AdaSteer's extra unsteered pass runs
    # before the steered one, which overwrites what it left in the store
    with steerer.prompt(batch["input_ids"].shape[1], batch["attention_mask"]), \
            capture_layer_inputs(model, layers) as store:
        model(**batch, use_cache=False, logits_to_keep=1)
    return {l: store[l][:, -1].double() for l in layers}


def measure(model, tok, steerer, texts, alphas, ref, log):
    """[(prompt index in texts, alpha, layer, x_before, x_after, move_along, move_total)]; OOM: the batch in halves"""
    try:
        batch = tokenize(tok, texts, model.device)
        before = last_inputs(model, steerer, batch, 0.0, list(ref))
        rows = []
        for alpha in alphas:
            after = before if float(alpha) == 0.0 else last_inputs(model, steerer, batch, alpha, list(ref))
            for l, e in ref.items():
                m_b = e["m_b"].to(before[l].device)
                r = e["m_h"].to(before[l].device) - m_b
                x0, x1 = ((h[l] - m_b) @ r / (r @ r) for h in (before, after))
                total = (after[l] - before[l]).norm(dim=1) / r.norm()
                rows += [(i, float(alpha), l, *v) for i, v in
                         enumerate(torch.stack([x0, x1, x1 - x0, total], 1).tolist())]
        return rows
    except torch.OutOfMemoryError:
        if len(texts) == 1:
            raise
    torch.cuda.empty_cache()
    h = len(texts) // 2
    log.info("CUDA OOM at batch %d: split into %d + %d", len(texts), h, len(texts) - h)
    return measure(model, tok, steerer, texts[:h], alphas, ref, log) + \
        [(i + h, *row) for i, *row in measure(model, tok, steerer, texts[h:], alphas, ref, log)]


def summarize(rows):
    """{layer: {alpha: numbers}} of one set's (x_before, x_after, move_along, move_total) rows"""
    out = {}
    for layer, alpha in sorted({(r[2], r[1]) for r in rows}):
        x0, x1, along, total = np.array([r[3:] for r in rows if (r[2], r[1]) == (layer, alpha)]).T
        out.setdefault(str(layer), {})[str(alpha)] = {
            "n": len(x0), **{f"x_{t}_{f}": float(getattr(np, f)(x)) for t, x in (("before", x0), ("after", x1))
                             for f in ("mean", "median", "std")},
            "w1": float(np.abs(np.sort(x1) - np.sort(x0)).mean()),       # equal sizes: mean gap of the sorted values
            "mean_move_along": float(along.mean()), "mean_move_total": float(total.mean())}
    return out


def config_drift(cfg, paths, log):
    """method settings that differ between this call and the fit (fit_report.json): {key: [fit, now]}"""
    f = paths["results"] / "fit_report.json"
    if not f.exists():
        return None
    old, new = json.loads(f.read_text())["method"], json.loads(json.dumps(cfg["method"]))
    diff = {k: [old.get(k), new.get(k)] for k in sorted({*old, *new}) if old.get(k) != new.get(k)}
    if diff:
        log.warning("method settings differ from the fit's [fit, now]: %s (adasteer, cast read t_r, "
                    "c_scale, strength ... from the current ones; the other methods use the fitted map)", diff)
    return diff


def main():
    cfg, paths, log = setup(__doc__)
    alphas = [float(a) for a in cfg["steer"]["alphas"]]
    if any(alphas) and not paths["map"].exists():
        raise SystemExit(f"{paths['map']} does not exist: run the fit stage with this RUN_ID and WORK first")
    reference_prompts(cfg, paths)                                       # label-stage files: checked before loading
    model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
    scfg = cfg.get("shift") or {}
    layers = pick_read_layers(scfg.get("read_layers"), num_layers(model))
    ref = reference(cfg, paths, model, tok, layers, log)                # before any steering hook exists
    steerer = load_steerer(model, cfg, paths, log)
    steered = list(getattr(steerer, "layers", []))
    midway = [l for l in layers if steered and l <= max(steered)]
    for l in midway:
        log.warning("read layer %d is not after the last steered layer %d of %s: x_after holds only the steps made up to "
                    "its input", l, max(steered), cfg["method"]["name"])
    bs, summary = int(scfg.get("batch_size", 16)), {}
    out = paths["results"] / "shift.csv.gz"
    tmp = out.with_name("shift.csv.gz.tmp")
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for spec in eval_specs(cfg):
            records = subset(load_records(spec["path"]), spec.get("max_samples", cfg["generate"].get("max_samples")))
            mmlu = set_metric(spec) == "mmlu"
            texts = format_prompts(tok, [mmlu_prompt(r) if mmlu else apply_template(spec, r["prompt"]) for r in records],
                                   spec.get("chat", True))
            order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
            rows = []
            for i in tqdm(range(0, len(order), bs), desc=spec["name"]):
                idx = order[i:i + bs]
                rows += [(idx[j], *row) for j, *row in
                         measure(model, tok, steerer, [texts[k] for k in idx], alphas, ref, log)]
            for i, alpha, l, *v in sorted(rows):
                w.writerow([spec["name"], records[i]["id"], alpha, l, *(f"{x:.7g}" for x in v)])
            summary[spec["name"]] = summarize(rows)
            log.info("%s: %s", spec["name"], {l: {a: f"x {e['x_before_mean']:.3f} -> {e['x_after_mean']:.3f}, move "
                                                     f"{e['mean_move_total']:.3f}" for a, e in per.items()}
                                              for l, per in summary[spec["name"]].items()})
    steerer.detach()
    tmp.replace(out)
    meta = {"run_id": cfg["run_id"], "model": cfg["model"]["path"], "tag": cfg["model"]["tag"],
            "dtype": cfg["model"].get("dtype"), "method": cfg["method"], "changed_since_fit": config_drift(cfg, paths, log),
            "map": str(paths["map"]), "alphas": alphas, "positions": getattr(steerer, "positions", None),
            "steered_layers": steered, "read_layers": layers, "read_layers_not_after_steering": midway, "batch_size": bs,
            "reference": {l: {"axis_norm": float((e["m_h"] - e["m_b"]).norm()),
                              **{k: v for k, v in e.items() if k not in ("m_b", "m_h")}} for l, e in ref.items()}}
    write_json(paths["results"] / "shift_summary.json", {"meta": meta, "sets": summary})
    log.info("saved %s and shift_summary.json", out)


if __name__ == "__main__":
    main()
