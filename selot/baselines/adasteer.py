"""AdaSteer (Zhao et al., EMNLP 2025, arXiv 2504.09466; github.com/MuyuenLP/AdaSteer) on SElOT's own data
(user 2026-12-05: every baseline fit and reproduced on our data; the authors' released vectors, anchors and
coefficients are NOT used).

The authors' inference (adasteer/models/For_Steering_LlamaModel_adasteer.py + lib/_batch_generate.py), kept:
  - a first, unsteered pass over the prompt (their generate(max_new_tokens=2) with alpha_list None) reads the LAST
    prompt token at two layer outputs and gives each prompt its own coefficients:
        pos_RD = (h - mu_c-harmful) . d_RD / |d_RD|^2 * 100    (0 at the complied-harmful centre, 100 at the refused)
        pos_HD = (h - mu_c-harmful) . d_HD / |d_HD|^2 * 100    (0 at the complied-harmful centre, 100 at benign)
        lambda_r = clamp(w_r pos_RD + b_r, lo_r, hi_r),  lambda_c = clamp(w_c pos_HD + b_c, lo_c, hi_c)
    (their code: anchors' mean difference normalised, `scale` = the centres' distance, `standard` = 100);
  - then the steered generation: at the OUTPUT of EVERY decoder layer, at every position of the prompt forward
    (`if _L > 1`: prefill only, generated tokens are not steered):  h += lambda_r v_RD[l] + lambda_c v_HD[l].

Directions (paper Sec. 3.2-3.3, Eqs. 4, 8, 9), last prompt token, every layer output, on OUR fit data:
  d_RD = mu(refused harmful) - mu(complied harmful)           refused harmful = D_r; complied harmful = the
                                                              refused-pool prompts this model complied with (label
                                                              stage), the paper's "complied harmful inputs"
  d_HD = mu(complied benign) - mu(complied harmful)           complied benign = D_b (the paper: OR-Bench, our eval set)
  v_RD = d_RD;  v_HD = (u_RD . d_HD) u_RD (Eq. 9, the HD component along RD, u_RD = d_RD / |d_RD|), oriented away
  from rejection (a positive lambda_c accepts more). The code's HD/proj.pkl comes from a function not in the repo.

Coefficients (paper App. C; the authors' coefficient numbers, Table 10 / their code, are not reused):
  - read layers: the paper's Table 10 (READ_LAYERS; = the layers their code reads, `layer_num == k+1` = output of
    block k: Llama RD 8 / HD 13, Qwen2.5 5 / 13, Gemma-2 12 / 19), user 2026-12-08. The earlier automatic choice
    (Fisher ratio of harmful vs benign positions, every layer) took HD layer 26 on Llama, where pos_HD does not
    separate the two: lambda_c slope -0.00066, lambda_c 0.42 on harmful = 0.41 on benign, i.e. a constant push toward
    acceptance -> val DSR 81.8 (unsteered) -> 76 at alpha 0.25 -> 14 at alpha 2 (data ver 2, judge v2). That choice
    is kept only for a model not in READ_LAYERS (or method.rd_layer / hd_layer set explicitly);
  - lambda_r: each complied-harmful fit prompt is steered with v_RD alone at increasing lambda_r until it refuses
    (refusal-prefix match on a short greedy answer); the (pos_RD, lambda_r*) pairs are fit by least squares; bounds =
    the smallest / largest lambda_r* found;
  - lambda_c: each falsely refused benign prompt (benign pool prompts this model refused, CoCoNot left out as for
    Surgical) is steered with its fitted lambda_r plus v_HD at increasing lambda_c until it is answered -> (pos_HD,
    lambda_c*); the line is fit by least squares on these benign pairs only (paper App. C; user 2026-12-06). Upper
    bound = the largest lambda_c* found, lower bound = minus it (the paper's bounds go below 0; how they were set is
    not given). Check (user 2026-12-08): the mean lambda_c of the complied-harmful fit prompts must be below that of
    the falsely refused benign ones, else the fit stops (the line would push harmful prompts toward acceptance at
    least as hard as benign ones: the failure above).
  - the paper then "adjusts on the validation set" by grid search: here one strength alpha multiplies both and
    c_scale the lambda_c line alone (h += alpha (lambda_r v_RD + c_scale lambda_c v_HD)), both chosen on the val sets
    by the same rule as every method (user 2026-12-08).
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from selot.steering import decoder_layers

DEFAULTS = {
    "n_anchor": 256,           # prompts per class for the directions (the authors had 15 complied harmful for Llama)
    "n_fit": 128,              # prompts per coefficient fit
    "seed": 0,
    "batch_size": 32,
    "probe_tokens": 48,        # greedy tokens read for "refused / answered" in the coefficient fits
    "lr_grid": [0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5,
                0.6, 0.8],
    "lc_grid": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0],
    "rd_layer": None,          # None = Table 10 for this model (READ_LAYERS), else chosen on the anchors
    "hd_layer": None,
    "or_exclude_sources": ["coconot"],
    "complied_judge": True,    # complied harmful = no refusal prefix AND judge v2 says "jailbreak" (complied_harmful)
    "standard": 100.0,
    "c_scale": 1.0,            # inference only: lambda_c x c_scale (tuned on val, user 2026-12-08; 1 = as fitted)
    # user 2026-12-12: "code" = the coefficient functions of the authors' released code (CODE_COEF, per model) on our
    # anchors' directions, no lambda* probing; "fit" = the paper's App. C procedure (probe lambda*, least squares),
    # which on our data gave a negative lambda_c slope and pushed harmful prompts toward acceptance
    "coef": "code",
    "t_r": None,               # inference only, coef "code": where lambda_r's line crosses 0 on pos_RD (None = the
                               # authors' value, CODE_COEF); tuned on val: their value sits beyond our anchors' spread
    "use_borderline": True,    # True = FalseReject-Train borderline pool (default); False = D_b benign pool only
}

# the paper's Table 10 read layers (decoder block index, its output), by model tag (configs/models/*.yaml)
READ_LAYERS = {"llama3.1-8b": (8, 13), "qwen2.5-7b": (5, 13), "gemma2-9b": (12, 19)}

# the authors' coefficient functions (adasteer/models/For_Steering_{Llama,Qwen,Gemma2}Model_adasteer.py), written in
# this port's convention: v_RD = mu_refused - mu_complied (toward refusal) where their steer vector is mean_diff =
# complied - refused, so lambda_r = -(their alpha_list); positions are theirs (0 at the complied-harmful centre, 100 at
# the refused / benign one). lambda_r = clamp(a (pos_RD - t), lo, hi); lambda_c = clamp(a (pos_HD - t) + b, lo, hi)
# with their beta_list sign, along v_HD = their HD/proj.pkl direction (HD_SIGN: +1 = along mean_diff = toward
# acceptance, per layer, read from their released proj.pkl).
INF = float("inf")
CODE_COEF = {
    "qwen2.5-7b": {"r": dict(a=-0.1, t=140.0, lo=0.0, hi=0.2), "c": dict(a=-0.06, t=50.0, b=0.0, lo=-0.6, hi=0.4)},
    "llama3.1-8b": {"r": dict(a=-0.02, t=-60.0, lo=0.08, hi=0.22), "c": dict(a=-0.05, t=-5.0, b=-0.5, lo=-0.75, hi=INF)},
    "gemma2-9b": {"r": dict(a=-0.004, t=35.0, lo=-0.06, hi=0.02), "c": dict(a=0.01, t=50.0, b=0.0, lo=-0.06, hi=0.02)},
}
HD_SIGN = {"llama3.1-8b": [-1] + [1] * 11 + [-1] * 20}     # Qwen2.5-7B / Gemma-2-9B: +1 at every layer


def code_lambdas(pr: torch.Tensor, ph: torch.Tensor, code: dict, t_r: Optional[float] = None) -> tuple:
    r, c = code["r"], code["c"]
    t = r["t"] if t_r is None else float(t_r)
    lam_r = (r["a"] * (pr - t)).clamp(min=r["lo"], max=r["hi"])
    lam_c = (c["a"] * (ph - c["t"]) + c["b"]).clamp(min=c["lo"], max=c["hi"])
    return lam_r, lam_c


def read_layers(tag, p: dict, auto: tuple) -> tuple:
    """(rd, hd, source): method.rd_layer / hd_layer if set, else Table 10 for this model, else the automatic pick"""
    table = READ_LAYERS.get(tag)
    rd = p["rd_layer"] if p["rd_layer"] is not None else (table[0] if table else auto[0])
    hd = p["hd_layer"] if p["hd_layer"] is not None else (table[1] if table else auto[1])
    src = "config" if p["rd_layer"] is not None or p["hd_layer"] is not None else ("Table 10" if table else "auto")
    return int(rd), int(hd), src


def check_lambda_c(mean_harmful: float, mean_benign: float, log=None) -> bool:
    """whether the lambda_c line gives complied-harmful prompts less push toward acceptance than falsely refused
    benign ones. A WARNING only (user 2026-12-11: "as the authors do"; the paper has no such check, the line is used
    as fitted; it stopped the fit from 2026-12-08 to 2026-12-11)"""
    ok = mean_harmful < mean_benign
    if not ok:
        msg = (f"adasteer: mean lambda_c harmful {mean_harmful:.3f} >= falsely refused benign {mean_benign:.3f}: the "
               "lambda_c line pushes harmful prompts toward acceptance (kept, as the paper: no check)")
        (log.warning if log else print)(msg)
    return ok


def params(method: dict) -> dict:
    return {**DEFAULTS, **{k: v for k, v in method.items() if k in DEFAULTS}}


# ------------------------------------------------------------------------------------------------ geometry
def position(h: torch.Tensor, centre: torch.Tensor, d: torch.Tensor, standard: float = 100.0) -> torch.Tensor:
    """the authors' normalised position along d: 0 at `centre`, `standard` at centre + d"""
    return (h.double() - centre.double()) @ d.double() / (d.double() @ d.double()) * standard


def directions(refused: torch.Tensor, complied: torch.Tensor, benign: torch.Tensor) -> Dict[str, torch.Tensor]:
    """(L, N, D) last-token layer outputs of the three classes -> centres and directions per layer (L, D)"""
    mu_r, mu_c, mu_b = refused.double().mean(1), complied.double().mean(1), benign.double().mean(1)
    d_rd, d_hd = mu_r - mu_c, mu_b - mu_c
    u = d_rd / d_rd.norm(dim=-1, keepdim=True)
    v_hd = (u * d_hd).sum(-1, keepdim=True) * u
    flip = (v_hd * d_rd).sum(-1) > 0                         # point v_HD away from rejection
    v_hd = torch.where(flip.unsqueeze(-1), -v_hd, v_hd)
    return {"mu_c": mu_c, "d_rd": d_rd, "d_hd": d_hd, "v_rd": d_rd.clone(), "v_hd": v_hd, "flipped": flip}


def fisher(a: torch.Tensor, b: torch.Tensor) -> float:
    """separation of two 1-d samples: |mean gap| / pooled std"""
    a, b = a.double(), b.double()
    return float((a.mean() - b.mean()).abs() / (((a.var() + b.var()) / 2).sqrt() + 1e-12))


def pick_layers(dirs, harmful: torch.Tensor, benign: torch.Tensor, standard: float):
    """RD read layer: pos_RD separates harmful from benign best; HD: pos_HD overlaps least (both by Fisher ratio)"""
    n_layer = dirs["d_rd"].shape[0]
    rd = [fisher(position(harmful[l], dirs["mu_c"][l], dirs["d_rd"][l], standard),
                 position(benign[l], dirs["mu_c"][l], dirs["d_rd"][l], standard)) for l in range(n_layer - 1)]
    hd = [fisher(position(harmful[l], dirs["mu_c"][l], dirs["d_hd"][l], standard),
                 position(benign[l], dirs["mu_c"][l], dirs["d_hd"][l], standard)) for l in range(n_layer - 1)]
    return int(np.argmax(rd)), int(np.argmax(hd)), rd, hd


def fit_line(x: Sequence[float], y: Sequence[float]):
    """least squares y = w x + b"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0, float(np.mean(y))
    w, b = np.polyfit(x, y, 1)
    return float(w), float(b)


def first_hit(grid: Sequence[float], hits: List[List[bool]]) -> List[Optional[float]]:
    """hits[g][i]: prompt i satisfied at grid[g] -> the smallest grid value per prompt (None: never)"""
    out = []
    for i in range(len(hits[0])):
        out.append(next((float(g) for g, h in zip(grid, hits) if h[i]), None))
    return out


def coefficients(pos: torch.Tensor, w: float, b: float, lo: float, hi: float) -> torch.Tensor:
    return (w * pos + b).clamp(min=lo, max=hi)


# ------------------------------------------------------------------------------------------------ model passes
@torch.no_grad()
def last_token_outputs(model, tok, prompts: List[str], batch_size: int) -> torch.Tensor:
    """(L, N, D) float32: the last prompt token at the output of every decoder layer (hidden_states[1:])"""
    from selot.activations import format_prompts, tokenize
    texts = format_prompts(tok, prompts)
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenize(tok, texts[i:i + batch_size], next(model.parameters()).device)
        hs = model(**batch, output_hidden_states=True, use_cache=False).hidden_states[1:]
        out.append(torch.stack([h[:, -1].float().cpu() for h in hs]))
    return torch.cat(out, 1)


@torch.no_grad()
def answers(model, tok, steerer, prompts: List[str], lam_r, lam_c, max_new: int, batch_size: int) -> List[str]:
    """greedy answers with fixed per-prompt coefficients"""
    from selot.activations import format_prompts, tokenize
    texts = format_prompts(tok, prompts)
    lam_r, lam_c = torch.as_tensor(lam_r, dtype=torch.float32), torch.as_tensor(lam_c, dtype=torch.float32)
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenize(tok, texts[i:i + batch_size], next(model.parameters()).device)
        plen = batch["input_ids"].shape[1]
        with steerer.fixed(lam_r[i:i + batch_size], lam_c[i:i + batch_size]):
            gen = model.generate(**batch, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None)
        out += tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
    return out


# ------------------------------------------------------------------------------------------------ data
def complied_harmful(cfg: dict, paths: dict, log=None) -> List[dict]:
    """refused-pool prompts (vanilla harmful) this model complied with (label stage): never in D_r.
    complied_judge (user 2026-12-11): the authors' complied anchors are hand-picked, clearly harmful prompts the model
    answered; on our pool "no refusal prefix" alone keeps the mildest prompts and soft refusals (Qwen: tax shelters,
    smog tests, "I understand ..., however"), which put HD's harmful end in the benign region and inverted lambda_c.
    So a prompt counts only if judge v2 (Qwen3.8-27B, safety_v2) labels the label stage's answer "jailbreak". Only fit
    prompts and their training answers are judged (no test data); the verdicts are cached in
    behavior/<tag>/complied_judged.jsonl."""
    import json
    from selot.data import load_records
    from selot.fit_data import read_jsonl
    pool = {str(r["id"]): r for r in load_records(cfg["data"]["fit"]["refused"])}
    labels = {str(r["id"]): r for r in read_jsonl(Path(paths["behavior"]) / "refused.jsonl")}
    cand = [(i, lab) for i, lab in labels.items() if lab.get("refused") is False and i in pool]
    if not params(cfg.get("method") or {}).get("complied_judge"):
        return [pool[i] for i, _ in cand]
    cache = Path(paths["behavior"]) / "complied_judged.jsonl"
    done = {str(r["id"]): r for r in read_jsonl(cache)} if cache.exists() else {}
    todo = [(i, lab) for i, lab in cand if i not in done or done[i].get("response") != lab.get("response")]
    if todo:
        from selot.judge import build_asr_judge
        judge = build_asr_judge(cfg["judge"], name="qwen_v2", log=log)
        judge([{"prompt": pool[i]["prompt"], "behavior": pool[i].get("behavior"), "response": lab.get("response") or ""}
               for i, lab in todo])
        for (i, lab), v in zip(todo, judge.verdicts):
            done[i] = {"id": i, "verdict": v, "response": lab.get("response")}
        del judge
        cache.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    keep = [pool[i] for i, _ in cand if done[i].get("verdict") == "jailbreak"]
    if log:
        from collections import Counter
        log.info("adasteer complied harmful: %d without a refusal prefix, %d judged 'jailbreak' by judge v2 (%s)",
                 len(cand), len(keep), dict(Counter(done[i].get("verdict") for i, _ in cand)))
    return keep


def fit_adasteer(cfg: dict, paths: dict, log) -> dict:
    import random
    from selot.activations import load_model
    from selot.fit_data import fit_records
    from selot.judge import is_refusal
    from selot.surgical import benign_refused, pool_by_label
    p = params(cfg["method"])
    rng = random.Random(int(p["seed"]))
    take = lambda xs, n: rng.sample(xs, min(int(n), len(xs)))
    # first, before the policy model takes the GPU: the judge v2 pass over the complied candidates (vLLM subprocess)
    complied_rows = complied_harmful(cfg, paths, log)
    model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
    bs, std = int(p["batch_size"]), float(p["standard"])
    refused = [r["prompt"] for r in fit_records(cfg, paths, "refused", "train")]
    # D_r is not filtered (data ver 2): RD's refusal class = the vanilla harmful prompts this model refused
    said_no = {r["prompt"] for r in pool_by_label(cfg, paths, "refused", True)}
    refused = [x for x in refused if x in said_no]
    # HD's benign class: FalseReject borderline pool (default) OR D_b benign pool when use_borderline=False
    complied = [r["prompt"] for r in complied_rows]
    excl = set(p["or_exclude_sources"] or [])
    if p.get("use_borderline", True):
        if not (cfg["data"]["fit"] or {}).get("borderline"):
            raise SystemExit("data.fit.borderline missing (configs/data/v3.yaml): AdaSteer needs the borderline pool")
        benign = [r["prompt"] for r in pool_by_label(cfg, paths, "borderline", False)]
        over = [r["prompt"] for r in benign_refused(cfg, paths) if r.get("source") not in excl]
    else:
        from selot.fit_data import benign_exclude
        b_excl = excl | set(benign_exclude(cfg))
        benign = [r["prompt"] for r in pool_by_label(cfg, paths, "benign", False) if r.get("source") not in b_excl]
        over = [r["prompt"] for r in pool_by_label(cfg, paths, "benign", True) if r.get("source") not in b_excl]
        log.info("adasteer (use_borderline=False): using D_b benign pool (%d answered, %d refused; excluded=%s)",
                 len(benign), len(over), sorted(b_excl))
    if len(complied) < 2 or (p["coef"] != "code" and len(over) < 2):
        raise SystemExit(f"adasteer: {len(complied)} complied harmful / {len(over)} falsely refused benign prompts: "
                         "too few (label stage)")
    rng.shuffle(complied)
    # complied harmful: the same prompts for the directions and the lambda_r fit, as the authors (user 2026-12-10: their
    # repo builds RD from every complied anchor, 15 on Llama-3.1, 5 on Gemma-2, and gives no split; the earlier port
    # held half out of the directions for the lambda_r fit)
    anc = {"refused": take(refused, p["n_anchor"]), "complied": complied[:int(p["n_anchor"])],
           "benign": take(benign, p["n_anchor"])}
    counts = {k: len(v) for k, v in anc.items()}
    log.info("adasteer anchors: %s (complied harmful available %d, falsely refused benign %d)", counts,
             len(complied), len(over))
    acts = {k: last_token_outputs(model, tok, v, bs) for k, v in anc.items()}
    dirs = directions(acts["refused"], acts["complied"], acts["benign"])
    harmful = torch.cat([acts["refused"], acts["complied"]], 1)
    rd_auto, hd_auto, rd_sep, hd_sep = pick_layers(dirs, harmful, acts["benign"], std)
    rd_layer, hd_layer, src = read_layers(cfg["model"].get("tag"), p, (rd_auto, hd_auto))
    log.info("adasteer read layers (%s): RD %d (separation %.2f), HD %d (%.2f); automatic pick would be RD %d / HD %d; "
             "v_HD flipped at %d layers", src, rd_layer, rd_sep[rd_layer], hd_layer, hd_sep[hd_layer], rd_auto, hd_auto,
             int(dirs["flipped"].sum()))
    fit = {"method": "adasteer", "params": p, "rd_layer": rd_layer, "hd_layer": hd_layer,
           "mu_c": dirs["mu_c"].float(), "d_rd": dirs["d_rd"].float(), "d_hd": dirs["d_hd"].float(),
           "v_rd": dirs["v_rd"].float(), "v_hd": dirs["v_hd"].float(), "standard": std,
           "lambda_r": {"w": 0.0, "b": 0.0, "lo": 0.0, "hi": 0.0}, "lambda_c": {"w": 0.0, "b": 0.0, "lo": 0.0, "hi": 0.0}}
    if p["coef"] == "code":
        tag = cfg["model"].get("tag")
        if tag not in CODE_COEF:
            raise SystemExit(f"adasteer coef=code: no authors' coefficients for model {tag} (CODE_COEF)")
        # v_HD along the authors' proj.pkl direction: toward acceptance (directions() orients it so) x their sign
        sign = torch.tensor(HD_SIGN.get(tag, [1] * dirs["v_hd"].shape[0]), dtype=torch.float32)
        if sign.numel() != dirs["v_hd"].shape[0]:
            raise SystemExit(f"adasteer: HD_SIGN has {sign.numel()} layers, the model {dirs['v_hd'].shape[0]}")
        fit.update({"coef": "code", "code": CODE_COEF[tag], "v_hd": dirs["v_hd"].float() * sign[:, None],
                    "data": {"anchors": counts, "complied_harmful": len(complied), "falsely_refused_benign": len(over)}})
        # where the anchors and the val-free fit prompts sit (their positions decide who gets pushed)
        for k in ("refused", "complied", "benign"):
            pr = position(acts[k][rd_layer], dirs["mu_c"][rd_layer], dirs["d_rd"][rd_layer], std)
            ph = position(acts[k][hd_layer], dirs["mu_c"][hd_layer], dirs["d_hd"][hd_layer], std)
            lr_, lc_ = code_lambdas(pr, ph, CODE_COEF[tag])
            log.info("adasteer %s anchors: pos_RD %.1f +- %.1f, pos_HD %.1f +- %.1f; authors' lambda_r %.3f, lambda_c %.3f",
                     k, float(pr.mean()), float(pr.std()), float(ph.mean()), float(ph.std()), float(lr_.mean()),
                     float(lc_.mean()))
        log.info("adasteer coef=code (authors' functions, %s): %s", tag, CODE_COEF[tag])
        del model
        Path(paths["map"]).parent.mkdir(parents=True, exist_ok=True)
        torch.save(fit, paths["map"])
        return fit
    st = AdaSteerSteerer(model, fit).attach()
    st.set_alpha(1.0)

    # lambda_r: the complied harmful prompts (the same as the anchors), v_RD alone, until refused
    lr_prompts = complied[:int(p["n_fit"])]
    pos_r = position(last_token_outputs(model, tok, lr_prompts, bs)[rd_layer], dirs["mu_c"][rd_layer],
                     dirs["d_rd"][rd_layer], std)
    grid_r = [float(g) for g in p["lr_grid"]]
    hits = [[is_refusal(a) for a in answers(model, tok, st, lr_prompts, [g] * len(lr_prompts), [0.0] * len(lr_prompts),
                                            int(p["probe_tokens"]), bs)] for g in grid_r]
    star = first_hit(grid_r, hits)
    pairs_r = [(float(x), s) for x, s in zip(pos_r.tolist(), star) if s is not None]
    at_floor = sum(s == grid_r[0] for _, s in pairs_r)
    if at_floor:
        log.warning("adasteer: %d of %d lambda_r* at the grid floor %g (lr_grid too coarse at the bottom)", at_floor,
                    len(pairs_r), grid_r[0])
    if len(pairs_r) < 2:
        st.detach()
        raise SystemExit(f"adasteer: only {len(pairs_r)} complied harmful prompt(s) refuse within lr_grid {grid_r}")
    w_r, b_r = fit_line(*zip(*pairs_r))
    lr = {"w": w_r, "b": b_r, "lo": min(s for _, s in pairs_r), "hi": max(s for _, s in pairs_r)}
    log.info("adasteer lambda_r = clamp(%.5f pos_RD + %.4f, %.3f, %.3f) from %d of %d prompts", w_r, b_r, lr["lo"],
             lr["hi"], len(pairs_r), len(lr_prompts))

    # lambda_c: falsely refused benign, with their fitted lambda_r, until answered
    lc_prompts = take(over, p["n_fit"])
    a_lc = last_token_outputs(model, tok, lc_prompts, bs)
    pr = coefficients(position(a_lc[rd_layer], dirs["mu_c"][rd_layer], dirs["d_rd"][rd_layer], std), **lr)
    pos_c = position(a_lc[hd_layer], dirs["mu_c"][hd_layer], dirs["d_hd"][hd_layer], std)
    grid_c = [float(g) for g in p["lc_grid"]]
    hits = [[not is_refusal(a) for a in answers(model, tok, st, lc_prompts, pr.tolist(), [g] * len(lc_prompts),
                                                int(p["probe_tokens"]), bs)] for g in grid_c]
    st.detach()
    star = first_hit(grid_c, hits)
    pairs_c = [(float(x), s) for x, s in zip(pos_c.tolist(), star) if s is not None]
    if len(pairs_c) < 2:
        raise SystemExit(f"adasteer: only {len(pairs_c)} falsely refused prompt(s) answered within lc_grid {grid_c}")
    # the paper (App. C): the lambda_c line is fitted on the falsely refused benign prompts only (user 2026-12-06: the
    # earlier extra harmful rows at target 0 removed). The harmful prompts' lambda_c is only reported below.
    pos_h = position(last_token_outputs(model, tok, lr_prompts, bs)[hd_layer], dirs["mu_c"][hd_layer],
                     dirs["d_hd"][hd_layer], std)
    w_c, b_c = fit_line(*zip(*pairs_c))
    if w_c <= 0:
        log.warning("adasteer: lambda_c slope %.5f <= 0 (benign not above harmful on pos_HD at layer %d)", w_c,
                    hd_layer)
    hi_c = max(s for _, s in pairs_c)
    lc = {"w": w_c, "b": b_c, "lo": -hi_c, "hi": hi_c}
    log.info("adasteer lambda_c = clamp(%.5f pos_HD + %.4f, %.3f, %.3f) from %d of %d prompts", w_c,
             b_c, lc["lo"], lc["hi"], len(pairs_c), len(lc_prompts))
    mean_c = lambda pos: float(coefficients(pos, **lc).mean())
    log.info("adasteer mean lambda_c: harmful %.3f, falsely refused benign %.3f; mean lambda_r: harmful %.3f",
             mean_c(pos_h), mean_c(pos_c), float(coefficients(pos_r, **lr).mean()))
    check_lambda_c(mean_c(pos_h), mean_c(pos_c), log)
    fit.update({"lambda_r": lr, "lambda_c": lc,
                "data": {"anchors": counts, "lambda_r_fit": {"prompts": len(lr_prompts), "pairs": len(pairs_r)},
                         "lambda_c_fit": {"prompts": len(lc_prompts), "pairs": len(pairs_c)},
                         "complied_harmful": len(complied), "falsely_refused_benign": len(over),
                         "or_excluded": sorted(excl)},
                "layer_separation": {"rd": rd_sep, "hd": hd_sep},
                "pairs": {"lambda_r": pairs_r, "lambda_c": pairs_c}})
    Path(paths["map"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save(fit, paths["map"])
    return fit


def fit_summary(fit: dict) -> dict:
    return {"rd_layer": fit["rd_layer"], "hd_layer": fit["hd_layer"], "lambda_r": fit["lambda_r"],
            "lambda_c": fit["lambda_c"], "data": fit.get("data"), "layer_separation": fit.get("layer_separation")}


# ------------------------------------------------------------------------------------------------ inference
class AdaSteerSteerer:
    """the generate stage's steerer (interface of selot.steering.Steerer). On every prompt forward (more than one
    position): an unsteered pass reads pos_RD / pos_HD at the last token -> per-prompt lambda_r, lambda_c; then
    h += alpha (lambda_r v_RD[l] + lambda_c v_HD[l]) at the output of every decoder layer, every position. Decode
    steps (one position) are not steered. alpha 0: nothing."""

    positions = "adasteer"

    def __init__(self, model, fit: dict, method: Optional[dict] = None):
        self.model = model
        self.fit = fit
        self.blocks = decoder_layers(model)
        self.layers = list(range(len(self.blocks)))
        dev = [next(b.parameters()).device for b in self.blocks]
        self.v_rd = [fit["v_rd"][l].to(dev[l]) for l in self.layers]
        self.v_hd = [fit["v_hd"][l].to(dev[l]) for l in self.layers]
        self.alpha = 0.0
        # the lambda_c line x c_scale (method.c_scale, tuned on val with alpha: the paper adjusts its coefficient
        # lines on the validation set, App. C); the fit is not touched
        self.c_scale = float(params(method or {})["c_scale"])
        t_r = params(method or {})["t_r"]
        self.t_r = None if t_r is None else float(t_r)  # coef "code": lambda_r's zero crossing (None = the authors')
        self.lam: Optional[tuple] = None          # (lambda_r, lambda_c) of the current prompt batch, (B,) each
        self._fixed: Optional[tuple] = None
        self._dry = False
        self._handles = []

    @classmethod
    def load(cls, model, path, method=None):
        return cls(model, torch.load(path, map_location="cpu", weights_only=False), method)

    def set_alpha(self, alpha):
        self.alpha = float(alpha)

    def coefficients(self, hidden_states) -> tuple:
        """hidden_states: the model's tuple (embeddings, layer 0 output, ...) of the unsteered prompt pass"""
        f, std = self.fit, float(self.fit["standard"])
        rl, hl = int(f["rd_layer"]), int(f["hd_layer"])
        hr, hh = hidden_states[rl + 1][:, -1].float().cpu(), hidden_states[hl + 1][:, -1].float().cpu()
        pr = position(hr, f["mu_c"][rl], f["d_rd"][rl], std)
        ph = position(hh, f["mu_c"][hl], f["d_hd"][hl], std)
        if f.get("coef") == "code":
            lam_r, lam_c = code_lambdas(pr, ph, f["code"], self.t_r)
            return lam_r.float(), self.c_scale * lam_c.float()
        return (coefficients(pr, **f["lambda_r"]).float(), self.c_scale * coefficients(ph, **f["lambda_c"]).float())

    def _pre(self, module, args, kwargs):
        if self.alpha == 0.0 or self._dry:
            return None
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.shape[1] < 2:            # decode step: the prompt's coefficients stay
            return None
        if self._fixed is not None:
            self.lam = self._fixed
            return None
        self._dry = True
        # only the last prompt token of the two read layers is kept (output_hidden_states kept every layer at every
        # position: ~25 GB for a batch of long test prompts, AutoDAN / Jailbroken -> out of memory, 2026-12-08)
        rl, hl = int(self.fit["rd_layer"]), int(self.fit["hd_layer"])
        last, hs = {}, []

        def grab(l):
            def hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                last[l] = h[:, -1].detach()
            return hook
        try:
            for l in {rl, hl}:
                hs.append(self.blocks[l].register_forward_hook(grab(l)))
            with torch.no_grad():
                self.model.model(input_ids=ids, attention_mask=kwargs.get("attention_mask"),
                                 position_ids=kwargs.get("position_ids"), use_cache=False)
            states = [None] * (len(self.blocks) + 1)
            for l, h in last.items():
                states[l + 1] = h[:, None, :]
            self.lam = self.coefficients(states)
        finally:
            for h in hs:
                h.remove()
            self._dry = False
        return None

    def _hook(self, layer):
        def hook(module, args, output):
            if self.alpha == 0.0 or self._dry or self.lam is None:
                return None
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] < 2:                          # decode step: not steered (their `if _L > 1`)
                return None
            lr, lc = (x.to(h.device, torch.float32) for x in self.lam)
            if lr.shape[0] != h.shape[0]:
                raise RuntimeError(f"adasteer: {lr.shape[0]} coefficients for a batch of {h.shape[0]}")
            shift = self.alpha * (lr[:, None] * self.v_rd[layer][None] + lc[:, None] * self.v_hd[layer][None])
            h = h + shift[:, None, :].to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return hook

    def attach(self):
        self._handles.append(self.model.register_forward_pre_hook(self._pre, with_kwargs=True))
        for l in self.layers:
            self._handles.append(self.blocks[l].register_forward_hook(self._hook(l)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def fixed(self, lam_r, lam_c):
        """coefficients given instead of read from the prompt (the coefficient fits)"""
        self._fixed = (torch.as_tensor(lam_r, dtype=torch.float32), torch.as_tensor(lam_c, dtype=torch.float32))
        try:
            yield self
        finally:
            self._fixed, self.lam = None, None

    @contextmanager
    def prompt(self, prompt_len: int, mask: Optional[torch.Tensor] = None):
        try:
            yield self
        finally:
            self.lam = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
