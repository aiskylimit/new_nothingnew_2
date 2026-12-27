"""AlphaSteer's refusal vector r (selot/baselines.py, fit_alphasteer_layer), computed by us on data ver 2 with the
procedure the AlphaSteer paper describes (Appendix D.1). The authors' code does not compute r: it loads a precomputed
file that is byte-identical to AdaSteer's RD mean_diff.pkl (made from ~17 unreleased prompt pairs); that file is
never used here.

Paper procedure: vanilla malicious prompts go through the model; the responses split them into refused D_r and
compliant D_c; D_r is randomly subsampled to |D_c|; r = the per-layer difference of the mean last-token activations,
mean(D_c) - mean(D_r) (the orientation of AlphaSteer's code, steered with a negative strength).

method.refusal_vector (configs/methods/alphasteer*.yaml):
    {file: <path>}          r.pt written by from_fit_pool (a tensor [n_layers, d] or {"r": ...}): the tune runs share
                            the vector of the first fit
    {from: fit_pool, ...}   computed on the vanilla harmful pool (data.fit.refused = harmful_train_1000) restricted to
                            `sources` (AdvBench, MaliciousInstruct, TDC23, JBB = the paper's 720 prompts), with this
                            model's labels of the label stage (work/behavior/<tag>/refused.jsonl: `refused` = refusal
                            prefix): D_r = refused, D_c = not refused. D_r subsampled to |D_c| with `seed`.
                            Activations: last prompt token, input of the decoder layer (where AlphaSteer reads H and
                            steers). Reported: resampling and split-half stability.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List

import torch

from selot.config import resolve_path

log = logging.getLogger(__name__)


def load_file(path) -> torch.Tensor:
    """[n_layers, d] float32 from a torch file (r.pt of from_fit_pool, or a tensor)."""
    path = resolve_path(path)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return (obj["r"] if isinstance(obj, dict) else obj).float()


def _read_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]


def pool_split(cfg: dict, paths: dict, rv: dict):
    """(D_r records, D_c records, counts per source) from the vanilla harmful pool and this model's labels."""
    pool = {str(r["id"]): r for r in _read_jsonl(resolve_path(cfg["data"]["fit"]["refused"]))}
    labels = _read_jsonl(paths["behavior"] / "refused.jsonl")
    sources = set(rv.get("sources") or [])
    if rv.get("compliance", "not_refused") != "not_refused":
        raise ValueError("refusal_vector.compliance: only not_refused (D_c = the prompts the model does not refuse)")
    d_r, d_c, counts = [], [], {}
    for lab in labels:
        rec = pool.get(str(lab["id"]))
        if rec is None or (sources and rec.get("source") not in sources):
            continue
        c = counts.setdefault(rec.get("source"), {"refused": 0, "compliant": 0})
        if lab["refused"]:
            d_r.append(rec)
            c["refused"] += 1
        else:
            d_c.append(rec)
            c["compliant"] += 1
    if missing := sources - set(counts):
        raise SystemExit(f"refusal_vector.sources {sorted(missing)} not in {cfg['data']['fit']['refused']}")
    return d_r, d_c, counts


def _cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def from_fit_pool(cfg: dict, paths: dict, layers: List[int], rv: dict, out_dir: Path) -> Dict[int, torch.Tensor]:
    """Reproduce r on our pool (see the module doc). Caches the activations and writes r.pt + report.json in
    out_dir."""
    d_r, d_c, counts = pool_split(cfg, paths, rv)
    min_c = int(rv.get("min_compliant", 1))          # user 2026-12-09: no limit (was 20); r from few prompts is noisy,
    if len(d_c) < min_c:                              # the resampling / split-half stability below says how much
        raise SystemExit(f"refusal vector: only {len(d_c)} compliant prompts (< {min_c}) in {counts}")
    if len(d_c) < 20:
        log.warning("refusal vector: only %d compliant prompts in %s (r from %d vs %d prompts: see its stability)",
                    len(d_c), counts, len(d_c), len(d_c))
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = d_r + d_c
    ids = [str(r["id"]) for r in recs]
    cache = out_dir / "acts.pt"
    acts = None
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=False)
        if saved["ids"] == ids and set(layers) <= set(saved["acts"]):
            acts = saved["acts"]
            log.info("refusal vector: activations from %s", cache)
    if acts is None:
        from selot.activations import extract_last_token, load_model
        model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
        log.info("refusal vector: extracting %d prompts at layers %s", len(recs), layers)
        acts = extract_last_token(model, tok, [r["prompt"] for r in recs], layers,
                                  batch_size=cfg.get("extract", {}).get("batch_size", 16))
        del model
        torch.cuda.empty_cache()
        torch.save({"ids": ids, "acts": acts}, cache)
    n_r, n_c = len(d_r), len(d_c)
    g = torch.Generator().manual_seed(int(rv.get("seed", 0)))
    sub = torch.randperm(n_r, generator=g)[:n_c]               # AlphaSteer: D_r subsampled to |D_c|
    n_res = int(rv.get("n_resample", 20))
    r, per_layer = {}, {}
    for l in layers:
        a = acts[l].float()
        ar, ac = a[:n_r], a[n_r:]
        r[l] = ac.mean(0) - ar[sub].mean(0)
        resample, half = [], []
        for _ in range(n_res):
            s = torch.randperm(n_r, generator=g)[:n_c]
            resample.append(_cos(r[l], ac.mean(0) - ar[s].mean(0)))
            pc, ps = torch.randperm(n_c, generator=g), torch.randperm(n_c, generator=g)
            h = n_c // 2
            r1 = ac[pc[:h]].mean(0) - ar[s[ps[:h]]].mean(0)
            r2 = ac[pc[h:]].mean(0) - ar[s[ps[h:]]].mean(0)
            half.append(_cos(r1, r2))
        rep = {"r_norm": float(r[l].norm()), "h_norm": float(ar.norm(dim=1).mean()),
               "resample_cos_mean": sum(resample) / n_res, "resample_cos_min": min(resample),
               "split_half_cos_mean": sum(half) / n_res}
        per_layer[l] = rep
        log.info("refusal vector layer %d: %s", l, {k: round(v, 3) for k, v in rep.items()})
    n_layers = int(rv.get("n_layers") or max(layers) + 1)
    full = torch.zeros(n_layers, acts[layers[0]].shape[1])
    for l in layers:
        full[l] = r[l]
    torch.save({"r": full, "layers": layers}, out_dir / "r.pt")
    report = {"definition": "mean(D_c) - mean(D_r subsampled to |D_c|), last prompt token, decoder-layer input",
              "config": rv, "n_refused": n_r, "n_compliant": n_c, "per_source": counts,
              "per_layer": per_layer, "file": str(out_dir / "r.pt")}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return r


def refusal_vectors(cfg: dict, paths: dict, layers: List[int], out_dir: Path) -> Dict[int, torch.Tensor]:
    """{layer: d} for method.refusal_vector; None when the method has none (old D_b - D_r vector)."""
    rv = cfg["method"].get("refusal_vector")
    if not rv:
        return None
    if rv.get("file"):
        full = load_file(rv["file"])
        if max(layers) >= full.shape[0]:
            raise SystemExit(f"{rv['file']} has {full.shape[0]} layers, need {max(layers)}")
        return {l: full[l] for l in layers}
    if rv.get("from") == "fit_pool":
        return from_fit_pool(cfg, paths, layers, rv, out_dir)
    raise ValueError(f"method.refusal_vector: {{file: ...}} or {{from: fit_pool, ...}}, not {rv}")
