import math
import torch
from common import hint, hunif
EPS = 1e-12

def nucleus(z, T, top_p):
    p = torch.softmax(z.double() / T, -1)
    sp, si = p.sort(dim=-1, descending=True, stable=True)
    cs = sp.cumsum(-1)
    keep_sorted = cs - sp < top_p
    keep = torch.zeros_like(keep_sorted).scatter(-1, si, keep_sorted)
    p = torch.where(keep, p, torch.zeros_like(p))
    return p / p.sum(-1, keepdim=True)

def inv_cdf(p, u):
    cdf = p.cumsum(-1)
    x = (u.double() * cdf[:, -1]).clamp(min=0)[:, None]
    k = torch.searchsorted(cdf, x, right=True).squeeze(-1)
    return k.clamp(max=p.shape[-1] - 1)

def U(dev, *parts_per_row):
    return torch.tensor([hunif(*p) for p in parts_per_row], dtype=torch.float64, device=dev)

class Greedy:

    def __init__(self, loop):
        self.loop = loop

    def __call__(self, ctx):
        return ctx['logits'][self.loop].argmax(-1)

class Dec2:

    def __init__(self, hi, lo, lam, alpha):
        self.e, self.a, self.lam, self.alpha = (hi, lo, lam, alpha)

    def __call__(self, ctx):
        le = torch.log_softmax(ctx['logits'][self.e], -1)
        la = torch.log_softmax(ctx['logits'][self.a], -1)
        ok = le >= le.max(-1, keepdim=True).values + math.log(self.alpha)
        s = torch.where(ok, le - self.lam * la, torch.full_like(le, -float('inf')))
        return s.argmax(-1)

class PairSampler:
    loops = (4,)

    def __init__(self, meta, T=1.0, top_p=0.95, horizon=32):
        self.meta, self.T, self.top_p, self.H = (meta, T, top_p, horizon)
        self.stats = {'repairs': 0}

    def target(self, ctx, loop=4, T=None):
        return nucleus(ctx['logits'][loop], self.T if T is None else T, self.top_p)

    def independent(self, p, ctx, purpose='ind'):
        u = U(p.device, *[(self.meta[r]['ns_row'], ctx['step'], purpose) for r in ctx['rows']])
        return inv_cdf(p, u)

class PairI(PairSampler):

    def __call__(self, ctx):
        return self.independent(self.target(ctx), ctx)

class PairT(PairSampler):

    def __call__(self, ctx):
        return self.independent(self.target(ctx, T=1.2), ctx)

class PairM(PairSampler):
    loops = (2, 4)

    def __call__(self, ctx):
        p2, p4 = (self.target(ctx, loop=2), self.target(ctx, loop=4))
        arm = torch.tensor([self.meta[r]['arm'] for r in ctx['rows']], device=p4.device)
        p = torch.where((arm == 0)[:, None], p2, p4)
        return self.independent(p, ctx)
CODE_BITS = 62
ONE = 1 << CODE_BITS

def code_block(ns_pair, j):
    return hint(ns_pair, 'sc', j) >> 256 - CODE_BITS

class PairS(PairSampler):

    def __init__(self, meta, perm=None, **kw):
        super().__init__(meta, **kw)
        self.perm, self._perm_dev = (perm, None)
        self.state = {}
        self.stats.update(live_repairs=0, max_state_bits=0)

    def __call__(self, ctx):
        p = self.target(ctx)
        dev = p.device
        rows, live = (ctx['rows'], ctx['live'].tolist())
        if self.perm is not None:
            if self._perm_dev is None or self._perm_dev.device != p.device:
                self._perm_dev = self.perm.to(dev)
            p = p[:, self._perm_dev]
        cdf = p.cumsum(-1)
        bnd = torch.floor(cdf / cdf[:, -1:] * float(ONE)).to(torch.int64)
        bnd[:, -1] = ONE
        bnd = torch.cummax(bnd, -1).values
        pend, q = ([], [])
        for j, r in enumerate(rows):
            st = self.state.get(r)
            if st is None:
                st = self.state[r] = [0, 1, 0]
            bits = code_block(self.meta[r]['ns_pair'], st[2])
            if st[2] == 0 and self.meta[r]['arm'] == 1:
                bits ^= 1 << CODE_BITS - 1
            x = st[0] * ONE + bits
            pend.append(x)
            q.append(x // st[1])
        qt = torch.tensor(q, dtype=torch.int64, device=dev)
        k = torch.searchsorted(bnd, qt[:, None], right=True).squeeze(-1).clamp(max=p.shape[-1] - 1)
        hi = bnd.gather(-1, k[:, None]).squeeze(-1)
        lo = torch.where(k > 0, bnd.gather(-1, (k - 1).clamp(min=0)[:, None]).squeeze(-1), torch.zeros_like(hi))
        lohi = torch.stack([lo, hi], -1).tolist()
        for j, r in enumerate(rows):
            if not live[j]:
                continue
            lo_j, hi_j = lohi[j]
            st = self.state[r]
            rem, w = (pend[j] - st[1] * lo_j, st[1] * (hi_j - lo_j))
            if not 0 <= rem < w:
                self.stats['live_repairs'] += 1
                raise RuntimeError(f'state invariant broken at row {r}')
            st[0], st[1], st[2] = (rem, w, st[2] + 1)
            self.stats['max_state_bits'] = max(self.stats['max_state_bits'], w.bit_length())
        return self._perm_dev[k] if self.perm is not None else k

class PairQ(PairSampler):

    def __init__(self, meta, key, k=64, steps=None, **kw):
        super().__init__(meta, **kw)
        self.key, self.k, self.steps = (key, k, steps)
        self.loops = (2, 4) if key in (2, 3) else (4,)

    def keys(self, ctx, p, idx):
        z4 = ctx['logits'][4].double().gather(-1, idx)
        w = p.gather(-1, idx)
        w = w / w.sum(-1, keepdim=True)
        if self.key == 1:
            y = z4
        else:
            y = z4 - ctx['logits'][2].double().gather(-1, idx)
        if self.key in (1, 2):
            return y - (w * y).sum(-1, keepdim=True)
        mx, my = ((w * z4).sum(-1, keepdim=True), (w * y).sum(-1, keepdim=True))
        vx = (w * (z4 - mx) ** 2).sum(-1, keepdim=True)
        cxy = (w * (z4 - mx) * (y - my)).sum(-1, keepdim=True)
        b = torch.where(vx < 1e-10, torch.zeros_like(vx), cxy / vx.clamp(min=1e-300))
        return y - my - b * (z4 - mx)

    def __call__(self, ctx):
        p = self.target(ctx)
        B, V = p.shape
        dev = p.device
        rows, s, live = (ctx['rows'], ctx['step'], ctx['live'].tolist())
        out = self.independent(p, ctx)
        if s >= self.H or (self.steps is not None and s not in self.steps):
            return out
        kk = min(self.k, V)
        tv, ti = p.sort(dim=-1, descending=True, stable=True)
        tv, ti = (tv[:, :kk], ti[:, :kk])
        key = self.keys(ctx, p, ti)
        key = torch.where(tv > 0, key, torch.zeros_like(key))
        tail = (1.0 - tv.sum(-1)).clamp(min=0)
        ids = torch.cat([ti, torch.full((B, 1), V, device=dev, dtype=ti.dtype)], -1)
        keys = torch.cat([key, torch.zeros(B, 1, device=dev, dtype=key.dtype)], -1)
        mass = torch.cat([tv, tail[:, None]], -1)
        o1 = ids.argsort(dim=-1, stable=True)
        o2 = keys.gather(-1, o1).argsort(dim=-1, stable=True)
        order = o1.gather(-1, o2)
        ids_o, mass_o = (ids.gather(-1, order), mass.gather(-1, order))
        uu_l, cp_l = ([0.5] * B, [False] * B)
        for j in range(0, B, 2):
            ra, rb = (rows[j], rows[j + 1] if j + 1 < B else None)
            if rb is None or self.meta[ra]['ns_pair'] != self.meta[rb]['ns_pair']:
                raise RuntimeError('pairs must occupy adjacent rows')
            if live[j] and live[j + 1]:
                u = hunif(self.meta[ra]['ns_pair'], s, 'q')
                uu_l[j], uu_l[j + 1] = (u, 1.0 - u)
                cp_l[j] = cp_l[j + 1] = True
        if not any(cp_l):
            return out
        uu = torch.tensor(uu_l, dtype=torch.float64, device=dev)
        cpl = torch.tensor(cp_l, dtype=torch.bool, device=dev)
        e = inv_cdf(mass_o, uu.clamp(EPS, 1 - EPS))
        tok = ids_o.gather(-1, e[:, None]).squeeze(-1)
        in_bin = tok == V
        if in_bin.any():
            pb = p.clone()
            pb.scatter_(-1, ti, 0.0)
            ub = U(dev, *[(self.meta[r]['ns_row'], s, 'bin') for r in rows])
            tok = torch.where(in_bin, inv_cdf(pb, ub), tok)
        return torch.where(cpl, tok, out)

class PairH(PairSampler):

    def __call__(self, ctx):
        p = self.target(ctx)
        rows, s, live, o = (ctx['rows'], ctx['step'], ctx['live'].tolist(), ctx['out'][:, :ctx['step']])
        ind = self.independent(p, ctx)
        same = (o[0::2] == o[1::2]).all(-1).tolist()
        u, c = ([0.5] * len(rows), [False] * len(rows))
        for j in range(0, len(rows), 2):
            ns = self.meta[rows[j]]['ns_pair']
            if self.meta[rows[j + 1]]['ns_pair'] != ns:
                raise RuntimeError('pairs must occupy adjacent rows')
            if live[j] and live[j + 1] and same[j // 2]:
                x = hunif(ns, s, 'h')
                u[j], u[j + 1] = (x, (x + 0.5) % 1.0)
                c[j] = c[j + 1] = True
        t = inv_cdf(p, torch.tensor(u, dtype=torch.float64, device=p.device))
        return torch.where(torch.tensor(c, device=p.device), t, ind)

def make_b(cell, meta, vords=None, horizon=32, top_p=0.95):
    kw = dict(top_p=top_p, horizon=horizon)
    if cell == 'c1':
        return PairI(meta, **kw)
    if cell == 'c8':
        return PairT(meta, **kw)
    if cell == 'c7':
        return PairM(meta, **kw)
    if cell == 'c2':
        return PairS(meta, perm=None, **kw)
    if cell == 'c3':
        return PairS(meta, perm=vords, **kw)
    ks = {'c4': 1, 'c5': 2, 'c6': 3}
    if cell == 'c9':
        return PairH(meta, **kw)
    if cell[:2] in ks and cell[2:] in ('a', 'b'):
        return PairQ(meta, key=ks[cell[:2]], steps={0} if cell[2:] == 'a' else set(range(1, horizon)), **kw)
    if cell in ks:
        return PairQ(meta, key=ks[cell], **kw)
    raise ValueError(cell)
