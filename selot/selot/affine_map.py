"""Per-layer affine steering map, shared by SELOT and every baseline.

Each layer stores the map T_l(h) = A1 h + b1 that full steering (alpha = 1) applies, as its displacement

    T_l(h) - h = s * h + D h + U (V^T h) + b0          (every term optional)

so that at strength alpha

    h <- A h + b,   A = I + alpha (diag(s) + D + U V^T),   b = alpha * b0.

Special cases:
    vector shift (difference in means, JA, ...):        only b0          ->  A = I,         b = alpha r
    AlphaSteer form (h <- h + lambda h Delta):          D = Delta^T      ->  A = I + l D,   b = 0
    SELOT (rank-k field):                               U, V, b0

Split maps (method.target: split) also keep the individual part of the field in extras V_ind (d x r), b0_ind (d):
g = g_shared + g_ind with g_ind(h) = U V_ind^T h + b0_ind (same U). alpha scales g_shared, g_ind is applied at most once:

    step(h, alpha) = alpha g_shared(h) + min(alpha, 1) g_ind(h) = alpha g(h) - max(alpha - 1, 0) g_ind(h)

Gated maps (SELOT-gated, selot.gated_fit) are not affine: no term above, everything in extras. With the
gate G(h_g) computed from one activation h_g (the last prompt token at runtime; h itself by default),

    T(h) - h = P sum_c G_c(h_g) [(A_c - I) P^T (h - mu_pool) + b_c]

    extras  P (d x k), mu_pool (d)                 transport subspace, as SELOT
            ot_A (C x k x k) = A_c - I, ot_b (C x k)  Gaussian OT of jailbreak component c onto the refused set
            gate_mu (d), gate_Q (d x m)            gate features z = (h - gate_mu) gate_Q (whitened top-m PCs)
            gate_tau, gate_temp                    G = sigmoid((L(z) - tau) / temp), L = log-odds jailbreak vs rest
            gmm gate:      gate_means (K x m), gate_chol (K x m x m), gate_logc (K), gate_class (K: 0 jailbreak,
                           1 benign, 2 refused); with C > 1 the jailbreak components are the transport components
                           and G_c = G * P(c | jailbreak, z)
            logistic gate: gate_w (m), gate_b (1); L = z w + b; C = 1
            union target:  gate_w, gate_b, gate_tau1 (jailbreak probe), gate_w2, gate_b2, gate_tau2 (harmful
                           probe); L = max(L1 - tau1, L2 - tau2), gate_tau = 0
            harmful / union target: tr_mj, tr_mr (k), tr_Lj, tr_Lr (k x k, precision Cholesky), tr_logdetj, tr_logdetr:
                           G_1 = G * r_j(y_g), r_j = P(jailbreak | y_g) from one Gaussian per set (D_j, D_r) at
                           y_g = P^T (h_g - mu_pool): prompts in the refused cloud get ~no step
            token gate (G3): tok_mu (d), tok_Q (d x m), tok_w (m), tok_b, tok_frac, tok_kmin, tok_tau: a harmful
                           probe on every prompt token, S = mean of its top k logits (token_score);
                           L = max(L, S - tok_tau) (scripts/token_gate.py)
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

FORMAT = "selot-affine-v1"
_TERMS = ("s", "D", "U", "V", "b0")


@dataclass
class LayerMap:
    s: Optional[torch.Tensor] = None     # d       diagonal term
    D: Optional[torch.Tensor] = None     # d x d   dense term
    U: Optional[torch.Tensor] = None     # d x r   low-rank term U V^T
    V: Optional[torch.Tensor] = None     # d x r
    b0: Optional[torch.Tensor] = None    # d       bias
    extras: Dict[str, torch.Tensor] = field(default_factory=dict)  # e.g. P, mu_pool (analysis only)

    def __post_init__(self):
        if (self.U is None) != (self.V is None):
            raise ValueError("U and V must be given together")

    @property
    def gated(self) -> bool:
        return "ot_A" in self.extras

    def gate(self, hg: torch.Tensor, tokens: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None):
        """(log-odds L, gate G in [0, 1], jailbreak-component weights G_c) for activations hg of shape (..., d).
        Token gate (G3, extras tok_*): tokens (..., n, d) are every prompt position of the same prompts, mask (..., n)
        the real (not padding) ones; without tokens, hg is the prompt's only token."""
        e = self.extras
        z = (hg.to(torch.float32) - e["gate_mu"]) @ e["gate_Q"]
        if "gate_w2" in e:                       # union of two probes, each past its own threshold
            logit = torch.maximum(z @ e["gate_w"] + e["gate_b"] - e["gate_tau1"],
                                  z @ e["gate_w2"] + e["gate_b2"] - e["gate_tau2"])
            comp = None
        elif "gate_w" in e:
            logit = z @ e["gate_w"] + e["gate_b"]
            comp = None
        else:
            diff = z.unsqueeze(-2) - e["gate_means"]                                 # (..., K, m)
            maha = torch.einsum("...km,kmn->...kn", diff, e["gate_chol"]).pow(2).sum(-1)
            lp = e["gate_logc"] - 0.5 * maha                                         # log pi_k N_k(z)
            jail = e["gate_class"] == 0
            lj = lp[..., jail]
            logit = torch.logsumexp(lj, -1) - torch.logsumexp(lp[..., ~jail], -1)
            comp = torch.softmax(lj, -1)
        if "tok_w" in e:                         # G3: OR the harmful token probe, top-k mean over the prompt
            logit = torch.maximum(logit, self.token_score(hg, tokens, mask) - e["tok_tau"])
        g = torch.sigmoid((logit - e["gate_tau"]) / e["gate_temp"])
        c = e["ot_A"].shape[0]
        gc = g.unsqueeze(-1) if c == 1 or comp is None else g.unsqueeze(-1) * comp
        if "tr_mj" in e:
            gc = gc * self.jailbreak_share(hg).unsqueeze(-1)
        return logit, g, gc

    def token_score(self, hg, tokens=None, mask=None):
        """S = mean of the top k token logits s_t of the harmful token probe, k = max(tok_kmin, ceil(tok_frac n)) of
        the n real prompt tokens (at most n): one high token in a long prompt is not enough"""
        e = self.extras
        st = hg.unsqueeze(-2) if tokens is None else tokens                         # (..., n, d)
        q = e["tok_Q"]
        zt = (st @ q.to(st.dtype)).float() - e["tok_mu"] @ q                         # projection in the model dtype
        s = zt @ e["tok_w"] + e["tok_b"]                                             # (..., n)
        if mask is None:
            mask = torch.ones(s.shape, dtype=torch.bool, device=s.device)
        n = mask.sum(-1).clamp_min(1)
        k = torch.minimum(torch.maximum(torch.ceil(e["tok_frac"] * n), e["tok_kmin"].to(n.dtype)), n.to(e["tok_frac"].dtype))
        top = torch.sort(s.masked_fill(~mask, float("-inf")), -1, descending=True).values
        rank = torch.arange(s.shape[-1], device=s.device)
        keep = rank < k.unsqueeze(-1)
        return torch.where(keep, top, torch.zeros_like(top)).sum(-1) / k

    def jailbreak_share(self, hg: torch.Tensor) -> torch.Tensor:
        """r_j = P(jailbreak | y) vs refused (harmful-target gate), y = P^T (hg - mu_pool); 1 without that gate"""
        e = self.extras
        if "tr_mj" not in e:
            return torch.ones(hg.shape[:-1], device=hg.device)
        y = (hg.to(torch.float32) - e["mu_pool"]) @ e["P"]
        lp = lambda n: e[f"tr_logdet{n}"] - 0.5 * ((y - e[f"tr_m{n}"]) @ e[f"tr_L{n}"]).pow(2).sum(-1)
        return torch.sigmoid(lp("j") - lp("r"))

    def terms(self):
        return {k: getattr(self, k) for k in _TERMS if getattr(self, k) is not None}

    def to(self, device=None, dtype=torch.float32) -> "LayerMap":
        move = lambda t: None if t is None else t.to(device=device, dtype=dtype)
        return LayerMap(**{k: move(getattr(self, k)) for k in _TERMS},
                        extras={k: move(v) for k, v in self.extras.items()})

    def displacement(self, h: torch.Tensor, gate_h: Optional[torch.Tensor] = None,
                     gate_tokens: Optional[torch.Tensor] = None, gate_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """T(h) - h for h of shape (..., d), computed in float32 (h is cast if needed). Gated maps: the gate comes
        from gate_h (shape (B, d) for h of shape (B, T, d): one gate per sequence), else from h itself; affine maps
        ignore gate_h."""
        if self.gated:
            return self._gated_displacement(h, gate_h, gate_tokens, gate_mask)
        h = h.to(torch.float32)
        out = torch.zeros_like(h)
        if self.s is not None:
            out = out + h * self.s
        if self.D is not None:
            out = out + h @ self.D.T
        if self.U is not None:
            out = out + (h @ self.V) @ self.U.T
        if self.b0 is not None:
            out = out + self.b0
        return out

    def _gated_displacement(self, h, gate_h=None, gate_tokens=None, gate_mask=None):
        e = self.extras
        h = h.to(torch.float32)
        _, _, gc = self.gate(h if gate_h is None else gate_h, gate_tokens, gate_mask)  # (..., C)
        if gate_h is not None and gate_h.dim() == h.dim() - 1:
            gc = gc.unsqueeze(-2)                                                    # one gate per sequence
        y = (h - e["mu_pool"]) @ e["P"]                                              # (..., k)
        delta = torch.einsum("...k,cjk->...cj", y, e["ot_A"]) + e["ot_b"]           # (..., C, k)
        return (gc.unsqueeze(-1) * delta).sum(-2) @ e["P"].T

    @property
    def split(self) -> bool:
        return "V_ind" in self.extras

    def displacement_ind(self, h: torch.Tensor) -> torch.Tensor:
        """g_ind(h), the individual part of a split map's displacement (float32)"""
        return (h.to(torch.float32) @ self.extras["V_ind"]) @ self.U.T + self.extras["b0_ind"]

    def step(self, h: torch.Tensor, alpha: float, **gate) -> torch.Tensor:
        """what steering at strength alpha adds to h: alpha (T(h) - h); split maps: the individual part at most once"""
        out = alpha * self.displacement(h, **gate)
        return out - (alpha - 1.0) * self.displacement_ind(h) if self.split and alpha > 1.0 else out

    def apply(self, h: torch.Tensor, alpha: float) -> torch.Tensor:
        """A h + b in float32."""
        return h.to(torch.float32) + self.step(h, alpha)

    def dense(self, alpha: float, d: int):
        """Explicit (A, b) at strength alpha (tests and small models only: A is d x d)."""
        if self.gated:
            raise ValueError("a gated map is not affine: no (A, b)")
        dev = next(iter(self.terms().values())).device
        a = torch.eye(d, device=dev)
        if self.s is not None:
            a = a + alpha * torch.diag(self.s)
        if self.D is not None:
            a = a + alpha * self.D
        if self.U is not None:
            a = a + alpha * self.U @ self.V.T
        b = alpha * self.b0 if self.b0 is not None else torch.zeros(d, device=dev)
        if self.split and alpha > 1.0:
            a = a - (alpha - 1.0) * self.U @ self.extras["V_ind"].T
            b = b - (alpha - 1.0) * self.extras["b0_ind"]
        return a, b


@dataclass
class AffineMap:
    method: str
    hidden_size: int
    layers: Dict[int, LayerMap]
    meta: dict = field(default_factory=dict)

    def to(self, device=None) -> "AffineMap":
        return AffineMap(self.method, self.hidden_size, {l: m.to(device) for l, m in self.layers.items()}, self.meta)

    def save(self, path):
        payload = {"format": FORMAT, "method": self.method, "hidden_size": self.hidden_size, "meta": self.meta,
                   "layers": {int(l): {**{k: v.cpu() for k, v in m.terms().items()},
                                       "extras": {k: v.cpu() for k, v in m.extras.items()}}
                              for l, m in self.layers.items()}}
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device=None) -> "AffineMap":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        layers = {}
        for l, entry in payload["layers"].items():
            entry = dict(entry)
            extras = entry.pop("extras", {})
            layers[int(l)] = LayerMap(**entry, extras=extras)
        return cls(payload["method"], payload["hidden_size"], layers, payload.get("meta", {})).to(device)
