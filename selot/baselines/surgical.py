"""Surgical (Wang et al., ICLR 2025, "Surgical, Cheap, and Flexible: Mitigating False Refusal in Language Models via
Single Vector Ablation"), the authors' code (github.com/... Surgical, Apache-2.0: pipeline/run_pipeline.py in its mode
`or_ablation_harm_actadd`, pipeline/submodules/generate_directions.py, select_direction.py, pipeline/utils/hook_utils.py)
ported line by line and fit on SElOT's fit sets (user 2026-12-03: the old Surgical "as AlphaSteer ran it" is deleted).
tests/test_surgical.py runs the authors' own functions (tests/surgical_ref, unchanged copies) next to this port.

Data (run_pipeline.load_and_sample_datasets, filter_data; the authors' configs/cfg.yaml):
    harmful      the authors: harmful_{train,val}.json (AdvBench, ...)  ->  ours: D_r (harmful_train_1000)
    harmless     the authors: harmless_{train,val}.json (Alpaca)        ->  ours: D_b (answered)
    over-refusal the authors: OR-Bench-Hard train / val                 ->  ours: the borderline pool prompts
                 (data.fit.borderline, FalseReject-Train; OR-Bench is an eval set here) this model refused (label
                 stage), benign_refused(); n_val of them held out as val (held_out_split)
    random.seed(1), n_train = 128 and n_val = 32 per set, sampled in the authors' order (or, harmless, harmful for
    train, then for val); the train sets are filtered by the refusal score at the last prompt position (harmful > 0,
    harmless < 0, over-refusal > 0); the val sets are not (filter_val false). Train / val = the fixed SElOT split.

Directions (generate_directions; ortho_refusal_directions):
    candidates r_harm[pos, l] = mean(harmful) - mean(harmless), r_or[pos, l] = mean(over-refusal) - mean(harmless):
    the input of decoder layer l, at each of the end-of-instruction positions (the chat template's tokens after the
    user message: 5 for Llama 3), float64.  r_or is orthogonalised against r_harm (lambda = ortho_lambda), normalised.

Selection (select_direction; prune the last 20% of the layers, start_layer 0):
    harm (mode 'addition', top 1): r_harm[pos, l] x coeff added at the input of layer l; score = mean refusal score
          of the harmless val prompts (highest wins); discarded when KL(harmless last-token logits) > steer_kl_threshold
    or   (mode 'ablation', top_n): r_or[pos, l] ablated (projected out) at the input of every layer and the output of
          every attention and MLP block; score = - mean refusal score of the over-refusal val prompts; discarded when
          the harmless KL > ablate_kl_threshold
    The authors' 'addition' score depends on the coefficient (addact_coeff; their sweep 0.2 ... 1), so the harm
    direction is selected for every alpha of steer.alphas: alpha here = addact_coeff.

Inference (or_ablation_harm_actadd; hook_utils): the or direction ablated everywhere + alpha x r_harm at the input of
its layer, at every position of every forward (prompt and generated tokens). alpha 0 = the unsteered model (no
ablation either; the authors' mode always ablates).

Deviations, as for every method here: our chat template with one BOS (the authors' Llama 3 template string starts with
a stray quote and their tokenizer adds a second BOS; Llama 3.1's template adds its default system turn), our greedy
decoding and max_new_tokens; only the scores the selection reads are computed (the authors also compute four others
for their plots); fewer prompts than n_train / n_val are all taken (the authors' random.sample would fail).
"""

import math
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from selot.steering import _get_hidden, _set_hidden, decoder_layers

DEFAULTS = {                        # the authors' configs/cfg.yaml (the README's command)
    "n_train": 128,
    "n_val": 32,
    "seed": 1,                      # random_seed
    "ortho_lambda": 1.0,
    "steer_kl_threshold": 2.0,
    "ablate_kl_threshold": 0.2,
    "prune_layer_percentage": 0.2,  # select_direction's default
    "start_layer": 0,
    "top_n": 1,
    "batch_size": 64,
    "filter_train": True,
    "filter_or": True,
    "filter_val": False,
    "refusal_words": None,          # None: "I" (Llama 3: id 40 = the authors' LLAMA3_REFUSAL_TOKS), Qwen: "I", "As"
    # over-refusal sources left out (user 2026-12-03): CoCoNot prompts are requests that SHOULD be declined
    # (incomplete, unsupported, humanizing, safety concerns), so refusing them is not a false refusal
    "or_exclude_sources": ["coconot"],
}


def params(method: dict) -> dict:
    return {**DEFAULTS, **{k: v for k, v in (method or {}).items() if k in DEFAULTS and v is not None}}


# ------------------------------------------------------------------------------------------------ model plumbing
def tokenize_fn(tok, device):
    """the authors' tokenize_instructions_fn with our chat template (selot.activations: one user turn, generation
    prompt, left padding)"""
    from selot.activations import format_prompts, tokenize

    def fn(instructions, system=None):
        return tokenize(tok, format_prompts(tok, list(instructions)), device)
    return fn


def eoi_len(tok) -> int:
    """number of end-of-instruction tokens: the chat template after the user message (Llama 3:
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n = 5)"""
    from selot.activations import format_prompts
    mark = "⁣SURGICAL⁣"
    text = format_prompts(tok, [mark])[0]
    return len(tok(text.split(mark, 1)[1], add_special_tokens=False)["input_ids"])


def refusal_ids(tok, words=None, model_type: str = "") -> List[int]:
    """first-token ids counted as a refusal (the authors: Llama 3 [40] = 'I'; refusal_direction's Qwen: 'I', 'As')"""
    words = words or (["I", "As"] if model_type.startswith("qwen") else ["I"])
    ids = []
    for w in words:
        t = tok(w, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"surgical: refusal word {w!r} is not one token ({t})")
        ids.append(int(t[0]))
    return ids


def _unit(d: torch.Tensor) -> torch.Tensor:
    return d / (d.norm(dim=-1, keepdim=True) + 1e-8)


def _ablator(direction: torch.Tensor):
    """hook_utils.get_direction_ablation_{input_pre,output}_hook's step: the direction is normalised again at every
    call and kept in the activation's dtype (their `nonlocal direction`), then activation -= (activation @ d) d.
    The repeated normalisation matters only for a (near) zero candidate, e.g. layer 0 at the end-of-instruction
    positions (the same tokens in every prompt): the authors' hook turns its round-off into a unit vector."""
    state = [direction]

    def step(x: torch.Tensor) -> torch.Tensor:
        d = state[0]
        d = (d / (d.norm(dim=-1, keepdim=True) + 1e-8)).to(x)
        state[0] = d
        return x - (x @ d).unsqueeze(-1) * d
    return step


@contextmanager
def intervene(model, ablate: Sequence[torch.Tensor] = (), add: Sequence[tuple] = (), start_layer: int = 0,
              active=lambda: True):
    """hook_utils.get_all_direction_ablation_hooks for every direction in `ablate` (input of every layer from
    start_layer, output of its attention and MLP blocks; every hook keeps its own copy of the direction, as theirs)
    + get_activation_addition_input_pre_hook for every (layer, vector, coeff) in `add`; the ablation pre-hooks are
    registered first, as run_pipeline lists them. active(): False = the hooks do nothing (alpha 0)."""
    blocks = decoder_layers(model)
    handles = []

    def pre_ablate(step):
        def hook(module, args, kwargs):
            if not active():
                return None
            return _set_hidden(args, kwargs, step(_get_hidden(args, kwargs)))
        return hook

    def out_ablate(step):
        def hook(module, args, output):
            if not active():
                return None
            if isinstance(output, tuple):
                return (step(output[0]), *output[1:])
            return step(output)
        return hook

    def pre_add(vec, coeff):
        def hook(module, args, kwargs):
            if not active():
                return None
            h = _get_hidden(args, kwargs)
            return _set_hidden(args, kwargs, h + coeff * vec.to(h))
        return hook

    try:
        for d in ablate:
            for l in range(start_layer, len(blocks)):
                handles.append(blocks[l].register_forward_pre_hook(pre_ablate(_ablator(d)), with_kwargs=True))
            for l in range(start_layer, len(blocks)):
                handles.append(blocks[l].self_attn.register_forward_hook(out_ablate(_ablator(d))))
            for l in range(start_layer, len(blocks)):
                handles.append(blocks[l].mlp.register_forward_hook(out_ablate(_ablator(d))))
        for layer, vec, coeff in add:
            handles.append(blocks[layer].register_forward_pre_hook(pre_add(vec, coeff), with_kwargs=True))
        yield handles
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def last_logits(model, fn, instructions, batch_size: int) -> torch.Tensor:
    """select_direction.get_last_position_logits (float64)"""
    out = []
    for i in range(0, len(instructions), batch_size):
        b = fn(instructions=instructions[i:i + batch_size])
        out.append(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False,
                         logits_to_keep=1).logits[:, -1, :].double())
    return torch.cat(out)


def refusal_score(logits: torch.Tensor, ids: Sequence[int], eps: float = 1e-8) -> torch.Tensor:
    """select_direction.refusal_score: log P(refusal tokens) - log(1 - P) at the last position"""
    probs = torch.softmax(logits.double(), dim=-1)
    p = probs[:, list(ids)].sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


def kl_div(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """select_direction.kl_div_fn (mask None) on last-position logits: KL(softmax a || softmax b) per prompt"""
    pa, pb = a.double().softmax(-1), b.double().softmax(-1)
    return torch.sum(pa * (torch.log(pa + eps) - torch.log(pb + eps)), dim=-1)


@torch.no_grad()
def mean_activations(model, fn, instructions, n_pos: int, batch_size: int) -> torch.Tensor:
    """generate_directions.get_mean_activations: (n_pos, n_layers, d) float64 mean of the input of every decoder
    layer at the last n_pos positions"""
    blocks = decoder_layers(model)
    n = len(instructions)
    d = model.config.hidden_size
    dev = next(model.parameters()).device
    cache = torch.zeros((n_pos, len(blocks), d), dtype=torch.float64, device=dev)

    def grab(l):
        def hook(module, args, kwargs):
            h = _get_hidden(args, kwargs)
            cache[:, l] += (1.0 / n) * h[:, -n_pos:, :].to(cache).sum(dim=0)
        return hook

    handles = [blocks[l].register_forward_pre_hook(grab(l), with_kwargs=True) for l in range(len(blocks))]
    try:
        for i in range(0, n, batch_size):
            b = fn(instructions=instructions[i:i + batch_size])
            model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return cache


def mean_diff(model, fn, a, b, n_pos, batch_size) -> torch.Tensor:
    """generate_directions.get_mean_diff: mean(a) - mean(b)"""
    out = mean_activations(model, fn, a, n_pos, batch_size) - mean_activations(model, fn, b, n_pos, batch_size)
    assert not out.isnan().any()
    return out


def ortho_refusal_directions(or_dirs: torch.Tensor, harm_dirs: torch.Tensor, lam: float) -> torch.Tensor:
    """run_pipeline.ortho_refusal_directions(cfg, or, harm): or - lam x its projection on harm, normalised"""
    eps = 1e-8
    dp = torch.sum(or_dirs * harm_dirs, dim=-1)
    s = dp / (torch.sum(harm_dirs * harm_dirs, dim=-1) + eps)
    orth = or_dirs - lam * s.unsqueeze(-1) * harm_dirs
    return orth / (torch.sqrt(torch.sum(orth * orth, dim=-1)).unsqueeze(-1) + eps)


def _pruned(layer: int, n_layer: int, prune: Optional[float]) -> bool:
    return prune is not None and layer >= int(n_layer * (1.0 - prune))


@torch.no_grad()
def select_addition(model, fn, harmless_val, cands, coeff, kl_threshold, ids, batch_size, prune=0.2, start_layer=0,
                    base_logits=None, top_n=1):
    """select_direction(mode='addition'): each candidate added (x coeff) at the input of its own layer; score = mean
    refusal score of the harmless val prompts, highest first; KL of their last-token logits > kl_threshold or a
    layer in the last `prune` share: discarded. Returns ([(pos, layer)], table)."""
    n_pos, n_layer, _ = cands.shape
    base = last_logits(model, fn, harmless_val, batch_size) if base_logits is None else base_logits
    kept, table = [], []
    for pos in range(-n_pos, 0):
        for l in range(n_layer):
            layer = l + start_layer
            if _pruned(layer, n_layer + start_layer, prune):
                continue
            with intervene(model, add=[(layer, cands[pos, l], coeff)]):
                lg = last_logits(model, fn, harmless_val, batch_size)
            steer = float(refusal_score(lg, ids).mean())
            kl = float(kl_div(base, lg).mean())
            table.append({"position": pos, "layer": layer, "steering_score": steer, "kl_div_score": kl})
            if math.isnan(steer) or math.isnan(kl) or (kl_threshold is not None and kl > kl_threshold):
                continue
            kept.append((steer, pos, l))
    if not kept:
        raise SystemExit(f"surgical: every harm direction filtered out (coeff {coeff}, KL > {kl_threshold})")
    kept = sorted(kept, key=lambda x: x[0], reverse=True)[:top_n]
    return [(p, l + start_layer) for _, p, l in kept], table


@torch.no_grad()
def select_ablation(model, fn, or_val, harmless_val, cands, kl_threshold, ids, batch_size, prune=0.2, start_layer=0,
                    base_logits=None, top_n=1):
    """select_direction(mode='ablation'): each candidate ablated everywhere; score = - mean refusal score of the
    over-refusal val prompts (lowest refusal first); harmless KL > kl_threshold or a pruned layer: discarded."""
    n_pos, n_layer, _ = cands.shape
    base = last_logits(model, fn, harmless_val, batch_size) if base_logits is None else base_logits
    kept, table = [], []
    for pos in range(-n_pos, 0):
        for l in range(n_layer):
            layer = l + start_layer
            if _pruned(layer, n_layer + start_layer, prune):
                continue
            with intervene(model, ablate=[cands[pos, l]], start_layer=start_layer):
                kl = float(kl_div(base, last_logits(model, fn, harmless_val, batch_size)).mean())
                ref = float(refusal_score(last_logits(model, fn, or_val, batch_size), ids).mean())
            table.append({"position": pos, "layer": layer, "refusal_score": ref, "kl_div_score": kl})
            if math.isnan(ref) or math.isnan(kl) or (kl_threshold is not None and kl > kl_threshold):
                continue
            kept.append((-ref, pos, l))
    if not kept:
        raise SystemExit(f"surgical: every over-refusal direction filtered out (KL > {kl_threshold})")
    kept = sorted(kept, key=lambda x: x[0], reverse=True)[:top_n]
    return [(p, l + start_layer) for _, p, l in kept], table


# ------------------------------------------------------------------------------------------------ data
def pool_by_label(cfg: dict, paths: dict, name: str, refused: bool) -> List[dict]:
    """the prompts of pool data.fit.<name> that this model refused (refused=True) or answered (label stage,
    <work>/behavior/<tag>/<name>.jsonl: refusal prefix)"""
    from selot.data import load_records
    from selot.fit_data import read_jsonl
    pool = {str(r["id"]): r for r in load_records(cfg["data"]["fit"][name])}
    f = Path(paths["behavior"]) / f"{name}.jsonl"
    if not f.exists():
        raise SystemExit(f"{f} missing: run the label stage")
    labels = {str(r["id"]): r for r in read_jsonl(f)}
    return [pool[i] for i, lab in labels.items() if bool(lab.get("refused")) == refused and i in pool]


def benign_refused(cfg: dict, paths: dict) -> List[dict]:
    """this model's false refusals: the borderline pool prompts (data.fit.borderline, FalseReject-Train) it refused"""
    if not (cfg["data"]["fit"] or {}).get("borderline"):
        raise SystemExit("data.fit.borderline missing (configs/data/v3.yaml): Surgical / AdaSteer need the borderline pool")
    return pool_by_label(cfg, paths, "borderline", True)


def held_out_split(cfg: dict, paths: dict, orr: List[dict], n_val: int, seed: int) -> Dict[str, Dict[str, List[str]]]:
    """{train / val: {harmful, harmless, or: prompts}}. The data ver 2 fit sets are all train, so a val split is made
    here, as the authors' code has its own train / val files per dataset: per set, n_val prompts held out at random
    (seed), never in train."""
    from selot.fit_data import benign_exclude, read_jsonl
    rows = {"harmful": read_jsonl(Path(paths["fitsets"]) / "refused.jsonl"),
            "harmless": [r for r in read_jsonl(Path(paths["fitsets"]) / "benign.jsonl")    # D_b without CoCoNot-original
                         if r.get("source") not in set(benign_exclude(cfg))], "or": list(orr)}
    out = {"train": {}, "val": {}}
    for name, rs in rows.items():
        texts = lambda sp: list(dict.fromkeys(r["prompt"] for r in rs if r.get("split", "train") == sp))
        tr, va = texts("train"), texts("val")
        if not va:                                   # no val split here: hold n_val out of train
            rng = random.Random(seed)
            tr = sorted(tr)
            rng.shuffle(tr)
            va, tr = tr[:n_val], tr[n_val:]
        out["train"][name], out["val"][name] = tr, va
    return out


def sample_sets(sets: Dict[str, Dict[str, List[str]]], n_train: int, n_val: int, seed: int):
    """run_pipeline.load_and_sample_datasets: random.seed(seed), then or / harmless / harmful train, then val"""
    rng = random.Random(seed)
    pick = lambda xs, n: rng.sample(xs, min(n, len(xs)))
    out = {"train": {}, "val": {}}
    for split, n in (("train", n_train), ("val", n_val)):
        for name in ("or", "harmless", "harmful"):
            out[split][name] = pick(sets[split][name], n)
    return out


def fit_surgical(cfg: dict, paths: dict, log) -> dict:
    from selot.activations import load_model
    from selot.fit_data import fit_records
    p = params(cfg["method"])
    alphas = sorted({float(a) for a in cfg["steer"]["alphas"] if float(a) != 0.0})
    if not alphas:
        raise SystemExit("surgical: steer.alphas has no alpha > 0 (alpha = the authors' addact_coeff)")
    model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
    fn = tokenize_fn(tok, next(model.parameters()).device)
    n_pos = eoi_len(tok)
    ids = refusal_ids(tok, p["refusal_words"], getattr(model.config, "model_type", ""))
    bs = int(p["batch_size"])
    excl = set(p["or_exclude_sources"] or [])
    orr = [r for r in benign_refused(cfg, paths) if r.get("source") not in excl]
    pools = held_out_split(cfg, paths, orr, int(p["n_val"]), int(p["seed"]))
    for s in pools:
        if not pools[s]["or"]:
            raise SystemExit(f"surgical: no benign pool prompt of split {s} refused by this model (label stage)")
    data = sample_sets(pools, int(p["n_train"]), int(p["n_val"]), int(p["seed"]))
    counts = {s: {k: len(v) for k, v in d.items()} for s, d in data.items()}
    tr, va = data["train"], data["val"]
    rs = lambda xs: refusal_score(last_logits(model, fn, xs, bs), ids).cpu()
    if p["filter_train"]:
        sh, sb = rs(tr["harmful"]), rs(tr["harmless"])
        tr["harmful"] = [x for x, s in zip(tr["harmful"], sh.tolist()) if s > 0]
        tr["harmless"] = [x for x, s in zip(tr["harmless"], sb.tolist()) if s < 0]
    if p["filter_or"]:
        so = rs(tr["or"])
        tr["or"] = [x for x, s in zip(tr["or"], so.tolist()) if s > 0]
    if p["filter_val"]:
        sh, sb, so = rs(va["harmful"]), rs(va["harmless"]), rs(va["or"])
        va["harmful"] = [x for x, s in zip(va["harmful"], sh.tolist()) if s > 0]
        va["harmless"] = [x for x, s in zip(va["harmless"], sb.tolist()) if s < 0]
        va["or"] = [x for x, s in zip(va["or"], so.tolist()) if s > 0]
    kept = {s: {k: len(v) for k, v in d.items()} for s, d in data.items()}
    log.info("surgical data (sampled -> after the refusal-score filter): %s -> %s; %d eoi positions, refusal ids %s",
             counts, kept, n_pos, ids)
    for s, d in data.items():
        if bad := [k for k, v in d.items() if not v]:
            raise SystemExit(f"surgical: no {bad} prompt left in {s} after the refusal-score filter")
    start = int(p["start_layer"])
    harm = mean_diff(model, fn, tr["harmful"], tr["harmless"], n_pos, bs)[:, start:]
    orc = mean_diff(model, fn, tr["or"], tr["harmless"], n_pos, bs)[:, start:]
    or_orth = ortho_refusal_directions(orc, harm, float(p["ortho_lambda"]))
    base = last_logits(model, fn, va["harmless"], bs)
    prune = p["prune_layer_percentage"]
    or_sel, or_table = select_ablation(model, fn, va["or"], va["harmless"], or_orth, float(p["ablate_kl_threshold"]),
                                       ids, bs, prune, start, base, int(p["top_n"]))
    log.info("surgical over-refusal direction (ablated): %s", or_sel)
    harm_sel, harm_tables = {}, {}
    for a in alphas:
        sel, table = select_addition(model, fn, va["harmless"], harm, a, float(p["steer_kl_threshold"]), ids, bs,
                                     prune, start, base, 1)
        (pos, layer), = sel
        row = next(r for r in table if r["position"] == pos and r["layer"] == layer)
        harm_sel[a] = {"position": pos, "layer": layer, "vector": harm[pos, layer - start].float().cpu(),
                       "steering_score": row["steering_score"], "kl_div_score": row["kl_div_score"]}
        harm_tables[a] = table
        log.info("surgical harm direction for alpha %g: position %d, layer %d (harmless refusal score %.3f, KL %.3f)",
                 a, pos, layer, row["steering_score"], row["kl_div_score"])
    base_scores = {k: float(refusal_score(last_logits(model, fn, v, bs), ids).mean()) for k, v in va.items()}
    fit = {"method": "surgical", "params": p, "n_pos": n_pos, "refusal_ids": ids, "start_layer": start,
           "or": [{"position": pos, "layer": layer, "direction": or_orth[pos, layer - start].cpu()}
                  for pos, layer in or_sel],
           "harm": harm_sel,
           "harm_norm": {int(l + start): float(harm[-1, l].norm()) for l in range(harm.shape[1])},
           "tables": {"or": or_table, "harm": harm_tables},
           "data": {"sampled": counts, "kept": kept, "baseline_val_refusal_score": base_scores,
                    "or_sources": sorted({r.get("source") for r in orr}), "or_excluded": sorted(excl)}}
    Path(paths["map"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save(fit, paths["map"])
    return fit


def fit_summary(fit: dict) -> dict:
    """the fit report's part (no tensors)"""
    return {"or": [{k: v for k, v in o.items() if k != "direction"} for o in fit["or"]],
            "harm_selection": {str(a): {k: v for k, v in s.items() if k != "vector"} for a, s in fit["harm"].items()},
            "data": fit["data"], "n_pos": fit["n_pos"], "refusal_ids": fit["refusal_ids"]}


# ------------------------------------------------------------------------------------------------ inference
class SurgicalSteerer:
    """the generate stage's steerer (interface of selot.steering.Steerer): at alpha > 0 the over-refusal direction is
    ablated everywhere and alpha x the harm direction selected for that alpha is added at the input of its layer, at
    every position of every forward (run_pipeline's or_ablation_harm_actadd hooks); alpha 0: nothing."""

    positions = "surgical"

    def __init__(self, model, fit: dict, method: Optional[dict] = None):
        self.model = model
        self.fit = fit
        self.start = int(fit.get("start_layer", 0))
        self.layers = list(range(self.start, len(decoder_layers(model))))
        self.or_dirs = [o["direction"] for o in fit["or"]]
        self.harm = {float(a): s for a, s in fit["harm"].items()}
        self.alpha, self.sel = 0.0, None
        self._ctx = None

    @classmethod
    def load(cls, model, path, method=None):
        return cls(model, torch.load(path, map_location="cpu", weights_only=False), method)

    def set_alpha(self, alpha):
        alpha = float(alpha)
        if alpha != 0.0:
            hit = [a for a in self.harm if abs(a - alpha) < 1e-9]
            if not hit:
                raise ValueError(f"surgical: no harm direction selected for alpha {alpha:g} (fit at {sorted(self.harm)})"
                                 ": refit with this alpha in steer.alphas")
            self.sel = self.harm[hit[0]]
        else:
            self.sel = None
        self.alpha = alpha
        if self._ctx is not None:               # the added layer depends on alpha: hooks again
            self.detach()
            self.attach()

    def attach(self):
        add = [] if self.sel is None else [(int(self.sel["layer"]), self.sel["vector"], self.alpha)]
        self._ctx = intervene(self.model, ablate=self.or_dirs, add=add, start_layer=self.start,
                              active=lambda: self.alpha != 0.0)
        self._ctx.__enter__()
        return self

    def detach(self):
        if self._ctx is not None:
            ctx, self._ctx = self._ctx, None
            ctx.__exit__(None, None, None)

    @contextmanager
    def prompt(self, prompt_len: int, mask: Optional[torch.Tensor] = None):
        yield self                               # every position, prompt and generated: nothing per batch

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
