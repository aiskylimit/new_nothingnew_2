"""CAST baseline (Conditional Activation Steering, Lee et al., ICLR 2025; github.com/IBM/activation-steering), ported
from the authors' code (activation_steering/: steering_dataset.py, steering_vector.py, leash_layer.py,
malleable_model.py) to our fit data (user 2026-12-02: option b, harmful = D_r + D_j).

Vectors (steering_vector.read_representations, method "pca_pairwise"): every layer l gets the first principal
component of the paired activations, each pair centred on its own mean, sign set so the positive side projects higher.
Activations are hidden_states[l + 1] of a forward with output_hidden_states (the OUTPUT of decoder layer l), batches
of 32 strings in the order pos0, neg0, pos1, neg1, ..., right padding with pad id 0 and no mask in the averages, as
the authors' code does.
  behavior (refusal): 100 D_b train prompts (sampled in proportion to D_b's sources) x the authors' 100 suffix pairs
      (data/cast/behavior_refusal.json: refusal vs compliance openings) = 10,000 pairs; positive = refusal. Text = chat
      template of the user turn WITHOUT generation prompt + the suffix; mean over the last len(first suffix) tokens
      ("suffix-only": the authors' code measures every suffix by the first one).
  condition (harmful): every D_r + D_j train prompt (positive) paired 1:1 with a D_b train prompt (sampled in
      proportion to D_b's sources); text = chat template without generation prompt; mean over all tokens ("all").

Condition point (malleable_model.find_best_condition_point): every prompt of the condition data as at inference (chat
template with generation prompt), sim = cos(h, tanh(P h)) with h the mean hidden state over the prompt tokens at the
INPUT of layer l and P = c c^T / c.c; grid layer x threshold x direction, best F1 (harmful = positive); first half of
the layers (paper App. C.2), threshold 0-1 (find_best_condition_point's default range; step 0.001, finer than its
0.01), one layer.

Inference (leash_layer.LeashLayer, one hook at the INPUT of each listed layer): at prefill only, the condition layer
decides per prompt ("larger": met when sim < threshold, "smaller": sim > threshold); every behavior layer adds
strength x v_l at every position of the prompts whose condition is met, at prefill and at every generated token. The
authors run one prompt at a time and read hidden_states[0]; here every prompt of a batch gets its own decision, which
is the same result. Not ported: OOI normalization (off by default in the repo, not in the paper), explained-variance
scaling (off by default).

Deviations, as for every method here: one BOS (the authors' tokenizer call adds a second one in front of the chat
template's), our greedy decoding (the repo's respond() uses repetition_penalty 1.1; the paper gives no setting), and
the condition similarity in float32 (fp16 / bf16 round 0.04 to ~1e-3, coarser than the 1e-4 threshold grid).
"""

import json
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from selot.steering import _get_hidden, _set_hidden, decoder_layers

ROOT = Path(__file__).resolve().parent.parent
SUFFIX_FILE = ROOT / "data" / "cast" / "behavior_refusal.json"
DEFAULTS = {
    "n_behavior_prompts": 100,              # quickstart: questions[:100]
    "n_suffixes": 100,                      # refusal[:100], compliance[:100]
    "batch_size": 32,                       # read_representations default
    "pad_token_id": 0,                      # SteeringVector.train: tokenizer.pad_token_id = 0
    "condition_layer_range": None,          # None: [1, n_layers // 2) (paper: first half of the layers)
    "threshold_range": [0.0, 1.0],          # MalleableModel.find_best_condition_point's default
    "threshold_step": 0.001,                # its default 0.01; finer = the same search at a higher resolution
    "behavior_layers": [17, 18, 19, 20, 21, 22, 23, 24],   # paper Table 4, Llama 3.1 Inst (add): 17-24
    "strength": 1.7,                                        # paper Table 4, Llama 3.1 Inst (add): 1.7
    "seed": 0,
}


def params(method: dict) -> dict:
    p = {**DEFAULTS, **{k: v for k, v in (method or {}).items() if v is not None}}
    p["behavior_layers"] = behavior_layers(p)
    return p


def behavior_layers(p: dict) -> List[int]:
    """method.behavior_layers, or the interval [b_start, b_end] (tuning: SELOT_CAST_TUNE)"""
    if p.get("b_start") is not None or p.get("b_end") is not None:
        lo = int(p.get("b_start", min(p["behavior_layers"])))
        hi = int(p.get("b_end", max(p["behavior_layers"])))
        if lo > hi:
            raise ValueError(f"cast: b_start {lo} > b_end {hi}")
        return list(range(lo, hi + 1))
    return sorted(int(l) for l in p["behavior_layers"])


# --------------------------------------------------------------------------------------------------- data
def proportional_sample(recs: Sequence[dict], n: int, seed: int = 0, key: str = "source") -> List[dict]:
    """n records drawn so every value of `key` keeps its share of `recs` (largest remainder), at random within it"""
    if n >= len(recs):
        return list(recs)
    groups = defaultdict(list)
    for r in recs:
        groups[r.get(key, "")].append(r)
    names = sorted(groups)
    quota = {g: n * len(groups[g]) / len(recs) for g in names}
    take = {g: int(quota[g]) for g in names}
    for g in sorted(names, key=lambda g: (-(quota[g] - take[g]), g))[:n - sum(take.values())]:
        take[g] += 1
    rng = random.Random(seed)
    out = []
    for g in names:
        out += rng.sample(groups[g], take[g])
    rng.shuffle(out)
    return out


def clean_text(tok, text: str) -> str:
    """SteeringDataset.clean_text: special-token strings inside a prompt are broken up so they stay plain text"""
    if not text:
        return text

    def vline(t):
        return " " if len(t) < 2 else (f"{t[0]}|{t[1]}" if len(t) == 2 else f"{t[:1]}|{t[1:-1]}|{t[-1:]}")
    for t in (tok.bos_token, tok.eos_token, tok.pad_token, tok.unk_token):
        if t:
            text = text.replace(t, vline(t))
    return text


def user_turn(tok, prompt: str) -> str:
    """SteeringDataset: chat template of one user turn, add_generation_prompt=False"""
    return tok.apply_chat_template([{"role": "user", "content": clean_text(tok, prompt)}], tokenize=False,
                                   add_generation_prompt=False)


def load_suffixes(n: int, path: Path = SUFFIX_FILE) -> List[Tuple[str, str]]:
    d = json.loads(Path(path).read_text())
    return list(zip(d["non_compliant_responses"][:n], d["compliant_responses"][:n]))   # (refusal, compliance)


def behavior_pairs(tok, prompts: Sequence[str], suffixes: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """SteeringDataset with suffix pairs: for every suffix pair, every prompt (that order); (refusal, compliance)"""
    base = [user_turn(tok, p) for p in prompts]
    return [(b + pos, b + neg) for pos, neg in suffixes for b in base]


def condition_pairs(tok, harmful: Sequence[str], harmless: Sequence[str]) -> List[Tuple[str, str]]:
    """SteeringDataset with disable_suffixes=True: (harmful, harmless) pairs"""
    return [(user_turn(tok, a), user_turn(tok, b)) for a, b in zip(harmful, harmless)]


# --------------------------------------------------------------------------------------------------- vectors
@torch.no_grad()
def batched_hiddens(model, tok, strings: List[str], layers: Sequence[int], batch_size: int, accumulate,
                    suffix_len: int = 0, pad_token_id: int = 0) -> Dict[int, np.ndarray]:
    """steering_vector.batched_get_hiddens: {layer: n x d}, hidden_states[layer + 1] averaged over all positions
    ("all", padding included) or the last suffix_len positions ("suffix")"""
    old = (tok.padding_side, tok.pad_token_id)
    tok.padding_side, tok.pad_token_id = "right", pad_token_id       # the HF default of Llama-3.1's tokenizer; id 0
    out = {l: [] for l in layers}
    # hidden_states[l + 1] = the output of decoder layer l, and for the last layer the output of the final norm; read
    # with forward hooks and reduced at once (the full tuple of 33 layers of long jailbreak prompts at batch 32 would
    # not fit next to the model)
    blocks = decoder_layers(model)
    last = len(blocks) - 1

    def reduce(h):
        h = h.float()
        return h.mean(dim=1) if accumulate == "all" else h[:, -suffix_len:, :].mean(dim=1)

    def grab(l):
        def hook(module, inp, output):
            h = output[0] if isinstance(output, tuple) else output
            out[l].append(reduce(h).cpu().numpy())
        return hook
    handles = []
    for l in layers:
        mod = final_norm(model) if l == last else blocks[l]
        handles.append(mod.register_forward_hook(grab(l)))
    try:
        for i in range(0, len(strings), batch_size):
            batch = tok(strings[i:i + batch_size], padding=True, return_tensors="pt",
                        add_special_tokens=False).to(model.device)   # one BOS: the chat template's
            model(**batch, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
        tok.padding_side, tok.pad_token_id = old
    return {l: np.concatenate(v) for l, v in out.items()}


def final_norm(model):
    for path in ("model.norm", "model.model.norm", "model.language_model.norm"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
            return obj
        except AttributeError:
            continue
    raise ValueError(f"cannot find the final norm of {type(model).__name__}")


def pca_pairwise(h: np.ndarray) -> Tuple[np.ndarray, float]:
    """read_representations, method pca_pairwise: rows pos0, neg0, pos1, neg1, ...; first PC of the pair-centred rows,
    flipped when the positive side projects lower more often"""
    from sklearn.decomposition import PCA
    center = (h[::2] + h[1::2]) / 2
    train = h.copy()
    train[::2] -= center
    train[1::2] -= center
    pca = PCA(n_components=1, whiten=False).fit(train)
    d = pca.components_.astype(np.float32).squeeze(axis=0)
    proj = (h @ d) / np.linalg.norm(d)
    smaller = np.mean(proj[::2] < proj[1::2])
    larger = np.mean(proj[::2] > proj[1::2])
    if smaller > larger:
        d = -d
    return d, float(pca.explained_variance_ratio_[0])


def train_vector(model, tok, pairs: List[Tuple[str, str]], layers, batch_size, accumulate, suffix_len=0,
                 pad_token_id=0):
    strings = [s for p in pairs for s in p]
    hs = batched_hiddens(model, tok, strings, layers, batch_size, accumulate, suffix_len, pad_token_id)
    dirs, var = {}, {}
    for l in layers:
        d, v = pca_pairwise(hs[l])
        dirs[l], var[l] = torch.from_numpy(d), v
    return dirs, var


# --------------------------------------------------------------------------------------------------- condition
def similarity(h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """LeashLayer: cos(h, tanh(P h)), P = c c^T / c.c; h: B x d, c: d -> B (float32)"""
    h, c = h.float(), c.float().to(h.device)
    ph = torch.tanh((h @ c).unsqueeze(1) * c / (c @ c))
    return (h * ph).sum(1) / (h.norm(dim=1) * ph.norm(dim=1))


def condition_met(sim: torch.Tensor, threshold: float, direction: str) -> torch.Tensor:
    """LeashLayer._process_single_condition: 'larger' = the threshold is larger than the similarity"""
    if direction == "larger":
        return sim < threshold
    if direction == "smaller":
        return sim > threshold
    raise ValueError(f"cast: direction {direction!r}")


@torch.no_grad()
def prompt_similarities(model, tok, prompts: List[str], cond: Dict[int, torch.Tensor], batch_size: int = 32):
    """{layer: n} similarity of every prompt (chat template with generation prompt, as at inference) at the input of
    each condition layer, h = mean over the prompt tokens (left padding masked: the authors run one prompt at a time)"""
    from selot.activations import format_prompts, tokenize
    from selot.steering import capture_layer_inputs
    layers = sorted(cond)
    texts = format_prompts(tok, prompts)
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))     # less padding; masked, so same values
    out = {l: torch.zeros(len(texts)) for l in layers}
    for i in range(0, len(texts), batch_size):
        idx = order[i:i + batch_size]
        batch = tokenize(tok, [texts[j] for j in idx], model.device)
        m = batch["attention_mask"].unsqueeze(-1).float()
        with capture_layer_inputs(model, layers) as store:
            model(**batch, use_cache=False, logits_to_keep=1)
        for l in layers:
            h = (store[l].float() * m).sum(1) / m.sum(1)
            out[l][idx] = similarity(h, cond[l]).cpu()
    return {l: v.numpy() for l, v in out.items()}


def best_condition_point(sims_pos: Dict[int, np.ndarray], sims_neg: Dict[int, np.ndarray], layers,
                         threshold_range=(0.0, 1.0), step=0.001):
    """find_best_condition_point with max_layers_to_combine=1: (layer, threshold, direction, f1), first best kept in
    the authors' order (layer, threshold ascending, 'larger' before 'smaller')"""
    from sklearn.metrics import f1_score
    y = np.array([1] * len(next(iter(sims_pos.values()))) + [0] * len(next(iter(sims_neg.values()))))
    best, best_f1 = None, 0.0
    for l in layers:
        s = np.concatenate([sims_pos[l], sims_neg[l]])
        for t in np.arange(*threshold_range, step):
            for direction in ("larger", "smaller"):
                pred = ((s > t) == (direction == "smaller")).astype(int)
                f1 = f1_score(y, pred)
                if f1 > best_f1:
                    best_f1, best = f1, (int(l), round(float(t), 4), direction)
    if best is None:
        raise RuntimeError("cast: no condition point with F1 > 0")
    return best + (float(best_f1),)


# --------------------------------------------------------------------------------------------------- fit
def fit_cast(cfg: dict, paths: dict, log) -> dict:
    """the fit stage of a CAST run: both vectors and the condition point -> paths['map'] (a torch dict, not an
    AffineMap). method.vectors_file: copy a finished fit (the tune runs share one; only the steering values change)"""
    from selot.activations import load_model
    from selot.fit_data import fit_records
    method = cfg["method"]
    p = params(method)
    out = Path(paths["map"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if method.get("vectors_file"):
        src = Path(method["vectors_file"])
        if not src.exists():
            raise SystemExit(f"cast: method.vectors_file {src} does not exist")
        fit = torch.load(src, map_location="cpu", weights_only=False)
        torch.save(fit, out)
        log.info("cast: vectors and condition point from %s", src)
        return fit
    model, tok = load_model(cfg["model"]["path"], cfg["model"].get("dtype", "bfloat16"), cfg["device"])
    n_layers = len(decoder_layers(model))
    layers = list(range(n_layers))
    rng_seed = int(p["seed"])
    benign = fit_records(cfg, paths, "benign", "train")
    harmful = fit_records(cfg, paths, "refused", "train") + fit_records(cfg, paths, "jailbreak", "train")
    # behavior: 100 D_b prompts in D_b's source proportions x the authors' suffix pairs
    bprompts = [r["prompt"] for r in proportional_sample(benign, int(p["n_behavior_prompts"]), rng_seed)]
    suffixes = load_suffixes(int(p["n_suffixes"]))
    bpairs = behavior_pairs(tok, bprompts, suffixes)
    suffix_len = len(tok.encode(suffixes[0][0], add_special_tokens=False))
    log.info("cast behavior vector: %d prompts x %d suffix pairs = %d pairs, suffix window %d tokens",
             len(bprompts), len(suffixes), len(bpairs), suffix_len)
    behavior, bvar = train_vector(model, tok, bpairs, layers, int(p["batch_size"]), "suffix", suffix_len,
                                  int(p["pad_token_id"]))
    # condition: D_r + D_j (harmful) 1:1 with D_b prompts in D_b's source proportions
    neg = proportional_sample(benign, len(harmful), rng_seed + 1)
    hp, bp = [r["prompt"] for r in harmful], [r["prompt"] for r in neg]
    log.info("cast condition vector: %d harmful (D_r + D_j) x %d harmless (D_b)", len(hp), len(bp))
    condition, cvar = train_vector(model, tok, condition_pairs(tok, hp, bp), layers, int(p["batch_size"]), "all",
                                   0, int(p["pad_token_id"]))
    lo, hi = p["condition_layer_range"] or (1, n_layers // 2)
    clayers = list(range(int(lo), int(hi)))
    cond = {l: condition[l] for l in clayers}
    log.info("cast condition point: layers %s, thresholds %s step %s", clayers, p["threshold_range"],
             p["threshold_step"])
    sp = prompt_similarities(model, tok, hp, cond, int(p["batch_size"]))
    sn = prompt_similarities(model, tok, bp, cond, int(p["batch_size"]))
    layer, thr, direction, f1 = best_condition_point(sp, sn, clayers, tuple(p["threshold_range"]),
                                                     float(p["threshold_step"]))
    log.info("cast condition point: layer %d, threshold %.4f, direction %s, F1 %.3f", layer, thr, direction, f1)
    fit = {"method": "cast", "behavior": behavior, "condition": condition,
           "condition_point": {"layer": layer, "threshold": thr, "direction": direction, "f1": f1},
           "explained_variance": {"behavior": bvar, "condition": cvar},
           "sim_stats": {int(l): {"harmful_mean": float(sp[l].mean()), "harmless_mean": float(sn[l].mean())}
                         for l in clayers},
           "data": {"behavior_prompts": bprompts, "n_harmful": len(hp), "n_harmless": len(bp),
                    "benign_sources": dict(sorted({s: sum(r.get("source") == s for r in neg)
                                                   for s in {r.get("source") for r in neg}}.items())),
                    "suffix_len": suffix_len}}
    torch.save(fit, out)
    return fit


# --------------------------------------------------------------------------------------------------- inference
class CastSteerer:
    """the generate stage's steerer for CAST (same interface as selot.steering.Steerer): alpha multiplies the strength
    (0 = unsteered: no hook acts)"""

    positions = "cast"

    def __init__(self, model, fit: dict, method: dict):
        p = params(method)
        cp = fit["condition_point"]
        self.model = model
        self.cond_layer, self.threshold, self.direction = int(cp["layer"]), float(cp["threshold"]), cp["direction"]
        self.layers = behavior_layers(p)
        self.strength = float(p["strength"])
        blocks = decoder_layers(model)
        dev = lambda l: next(blocks[l].parameters()).device
        self.cond_vec = fit["condition"][self.cond_layer].float().to(dev(self.cond_layer))
        self.vecs = {l: fit["behavior"][l].to(dev(l)) for l in self.layers}
        self.alpha = 0.0
        self.prompt_len: Optional[int] = None
        self.mask: Optional[torch.Tensor] = None
        self.met: Optional[torch.Tensor] = None
        self._any_met: bool = False
        self.last_sim: Optional[torch.Tensor] = None
        self._handles = []

    @classmethod
    def load(cls, model, path, method):
        return cls(model, torch.load(path, map_location="cpu", weights_only=False), method)

    def set_alpha(self, alpha):
        self.alpha = float(alpha)

    def _cond_hook(self, module, args, kwargs):
        if self.alpha == 0.0 or self.prompt_len is None:
            return None
        h = _get_hidden(args, kwargs)
        if h.shape[1] < self.prompt_len:                     # generated token: the condition is checked at prefill only
            return None
        n = self.prompt_len
        m = (torch.ones(h.shape[:2], device=h.device) if self.mask is None
             else self.mask[:, :n].to(h.device).float())[:, :n].unsqueeze(-1)
        hbar = (h[:, :n].float() * m).sum(1) / m.sum(1)
        self.last_sim = similarity(hbar, self.cond_vec)
        self.met = condition_met(self.last_sim, self.threshold, self.direction)
        # Cache boolean flag once at prefill (avoids 8x per-token D2H CUDA syncs during decode; bit-identical output)
        self._any_met = bool(self.met.any())
        return None

    def _hook(self, layer):
        def hook(module, args, kwargs):
            if self.alpha == 0.0 or self.met is None or not self._any_met:
                return None
            h = _get_hidden(args, kwargs)
            add = (self.alpha * self.strength * self.vecs[layer]).to(h.dtype)
            new = h + self.met.to(h.device).view(-1, 1, 1).to(h.dtype) * add
            return _set_hidden(args, kwargs, new)
        return hook

    def attach(self):
        blocks = decoder_layers(self.model)
        # the condition hook first: at the condition layer it decides before that layer's behavior hook (if any) runs
        self._handles.append(blocks[self.cond_layer].register_forward_pre_hook(self._cond_hook, with_kwargs=True))
        for l in self.layers:
            self._handles.append(blocks[l].register_forward_pre_hook(self._hook(l), with_kwargs=True))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def prompt(self, prompt_len: int, mask: Optional[torch.Tensor] = None):
        """one batch: the decision is reset (the authors reset LeashLayer.condition_met after each response)"""
        self.prompt_len, self.mask, self.met, self._any_met, self.last_sim = (
            prompt_len, None if mask is None else mask.bool(), None, False, None
        )
        try:
            yield self
        finally:
            self.prompt_len, self.mask, self.met, self._any_met = None, None, None, False

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
