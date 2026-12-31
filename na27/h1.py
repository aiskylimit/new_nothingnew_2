import argparse, glob, hashlib, json, math, os, random, re, time
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
from core import Core, rope
BASE, OUT = (os.environ['LP_BASE'], os.environ['LP_OUT'])
DEV = os.environ.get('LP_DEV', 'cuda')
FUSE, KV_GB, GROW = (int(os.environ.get('LP_FUSE', '2')), float(os.environ.get('LP_KV', '45')), 256)
HEAD = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{q}\n\n### Response:'
STOPS = ('Question', 'USER', 'ASSISTANT', 'Instruction', 'Response')
CAP = {'gsm': 512, 'dev': 512, 'm500': 2048, 'mdev': 2048, 'mt': 2048, 'gp': 512, 'sv': 512, 'as': 512, 'ma': 512}
NAMES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)

def h(*k):
    return hashlib.sha256('|'.join(map(str, k)).encode()).hexdigest()

class Lora(nn.Module):

    def __init__(self, base, ctx, r=16, scale=2.0):
        super().__init__()
        self.base, self.ctx, self.scale = (base, ctx, scale)
        w = base.weight
        self.A = nn.Parameter(torch.empty(r, w.shape[1], device=w.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(w.shape[0], r, device=w.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        if self.ctx.get('skip'):
            return self.base(x)
        A, B, u = (self.A, self.B, self.ctx.get('part'))
        if u is not None:
            k = A.shape[0] // 4
            A, B = (A[u * k:(u + 1) * k], B[:, u * k:(u + 1) * k])
        d = F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype)) * self.scale
        g = self.ctx.get('g')
        return self.base(x) + (d if g is None else d * g.to(d.dtype)[:, None, None])
RANK = 1024

def fixed(m):
    W, g = ([getattr(m.layers[0], n).weight for n in NAMES], torch.Generator().manual_seed(0))
    i, o = (max((w.shape[1] for w in W)), max((w.shape[0] for w in W)))
    return [torch.empty(a, b).uniform_(-math.sqrt(6 / b), math.sqrt(6 / b), generator=g).to(W[0].device) for a, b in ((RANK, i), (o, RANK))]

class Vec(nn.Module):

    def __init__(self, base, ctx, A, B):
        super().__init__()
        w = base.weight
        self.base, self.ctx, self.fix = (base, ctx, (A[:, :w.shape[1]].to(w.dtype), B[:w.shape[0]]))
        self.d = nn.Parameter(torch.full((RANK,), 0.1, device=w.device))
        self.b = nn.Parameter(torch.zeros(w.shape[0], device=w.device))

    def mat(self):
        return (self.b[:, None] * self.d[None] * self.fix[1]).to(self.fix[0].dtype)

    def forward(self, x):
        c = self.ctx
        W = c.get('W')
        if W is None:
            w = self.mat()
        else:
            w = W[self] if self in W else W.setdefault(self, self.mat())
        if c.get('vx') is not x:
            c['vx'], c['va'] = (x, F.linear(x, self.fix[0]))
        d, g = (F.linear(c['va'], w), c.get('g'))
        return self.base(x) + (d if g is None else d * g.to(d.dtype)[:, None, None])
CLIP = {24: 20.0, 48: 24.0}

class Mod(nn.Module):

    def __init__(self, d, clip, s=256):
        super().__init__()
        mlp = lambda a, b: nn.Sequential(nn.Linear(a, a // 4), nn.SiLU(), nn.Linear(a // 4, a // 4), nn.SiLU(), nn.Linear(a // 4, b))
        self.clip, self.s = (clip, s)
        self.nz, self.ns, self.enc, self.dec, self.fix = (nn.LayerNorm(d), nn.LayerNorm(s), mlp(d + s, s), nn.Linear(s, 1, bias=False), mlp(d, d))
        for l in (self.enc[-1], self.fix[-1]):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(self, x, z, S):
        a, z = (x.float(), z.float())
        if S is None:
            S = z.new_zeros(*z.shape[:-1], self.s)
        d = z - a
        S = self.enc(torch.cat([self.nz(z), self.ns(S)], -1)) + S
        d = d + self.fix(d)
        d = d * (self.clip / (d.norm(dim=-1, keepdim=True) + 1e-06)).clamp(max=1.0)
        return ((a + 2 * torch.sigmoid(self.dec(S)) * d).to(x.dtype), S)

def add(m, seed, vec=False, mod=False):
    torch.manual_seed(seed)
    ctx, par = ({}, [])
    if mod:
        ctx['mod'] = Mod(m.c['hidden_size'], CLIP[m.n_layers]).to(m.norm.weight.device).float()
        return (ctx, list(ctx['mod'].parameters()))
    if vec:
        A, B = fixed(m)
        A = A.to(m.layers[0].q_proj.weight.dtype)
        for l in m.layers:
            for n in NAMES:
                w = Vec(getattr(l, n), ctx, A, B)
                setattr(l, n, w)
                par += [w.d, w.b]
        return (ctx, par)
    for l in m.layers:
        for n in NAMES:
            w = Lora(getattr(l, n), ctx)
            setattr(l, n, w)
            par += [w.A, w.B]
    return (ctx, par)

def fwd(m, ids, ctx, gates=None):
    B, T = ids.shape
    x = m.embed_tokens(ids)
    cos, sin = m._cos_sin(torch.arange(T, device=ids.device)[None], x.dtype)
    out, train = ([], torch.is_grad_enabled())
    ctx['W'], S = ({}, None)
    for u in range(m.n_loops):
        ctx['g'] = None if gates is None else gates[u]
        ctx['skip'] = bool(ctx.get('tail')) and u < m.n_loops - ctx['tail']
        ctx['part'] = u if ctx.get('ind') else None
        torch.set_grad_enabled(train and (not ctx['skip']))
        x0 = x
        for l in m.layers:
            r = x
            y = l.input_layernorm(x)
            q, k, v = (p(y).view(B, T, -1, l.hd).transpose(1, 2) for p in (l.q_proj, l.k_proj, l.v_proj))
            a = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v, is_causal=True)
            x = r + l.input_layernorm_2(l.o_proj(a.transpose(1, 2).reshape(B, T, -1)))
            r = x
            y = l.post_attention_layernorm(x)
            x = r + l.post_attention_layernorm_2(l.down_proj(F.silu(l.gate_proj(y)) * l.up_proj(y)))
        x = m.norm(x)
        if ctx.get('mod'):
            x, S = ctx['mod'](x0, x, S)
        out.append(x)
    ctx['g'], ctx['skip'], ctx['part'] = (None, False, None)
    ctx['W'] = ctx['vx'] = ctx['va'] = None
    torch.set_grad_enabled(train)
    return out

def once(m, x, cos, sin):
    B, T, _ = x.shape
    off_ = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
    for l in m.layers:
        r = x
        y = l.input_layernorm(x)
        q, k, v = (p(y).view(B, T, -1, l.hd).transpose(1, 2) for p in (l.q_proj, l.k_proj, l.v_proj))
        a = (rope(q, cos, sin) @ rope(k, cos, sin).transpose(2, 3) / math.sqrt(l.hd)).float().masked_fill(off_, float('-inf')).softmax(-1).to(v.dtype) @ v
        x = r + l.input_layernorm_2(l.o_proj(a.transpose(1, 2).reshape(B, T, -1)))
        r = x
        y = l.post_attention_layernorm(x)
        x = r + l.post_attention_layernorm_2(l.down_proj(F.silu(l.gate_proj(y)) * l.up_proj(y)))
    return m.norm(x)

def slope(m, x, ok, gen):
    v = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device) * ok[:, :, None]
    v = v / v.flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None]
    s = v.abs().amax((1, 2), keepdim=True)
    cos, sin = m._cos_sin(torch.arange(x.shape[1], device=x.device)[None], x.dtype)
    j = torch.func.jvp(lambda z: once(m, z, cos, sin), (x,), ((v / s).to(x.dtype),))[1]
    return ((j.float() * s * ok[:, :, None]) ** 2).sum()

def encode(tok, q, a, cap=1024):
    p = HEAD.format(q=q)
    ids, pre = (tok(p + '\n' + a, add_special_tokens=False)['input_ids'], tok(p, add_special_tokens=False)['input_ids'])
    b = len(pre)
    while b and ids[:b] != pre[:b]:
        b -= 1
    ids = ids + [tok.eos_token_id]
    return (ids, b) if len(ids) <= cap else None

def tail(tok, ids, b):
    a = max(b, len(ids) - 80)
    S = [tok.decode([t]) for t in ids[a:-1]]
    s, out, p = (''.join(S), [], 0)
    C = [(m, s.find('\n', m) if s.find('\n', m) >= 0 else len(s)) for m in (s.rfind(k) + len(k) for k in ('####', 'The answer is:') if k in s)]
    for j, x in enumerate(S):
        q = p + len(x)
        if x.strip() and any((q > u and p < v for u, v in C)):
            out.append(a + j)
        p = q
    return out

def mix(tok, ex, E, kind, seed, share=0.05):
    c = os.path.join(OUT, 'big', f'mix_{len(ex)}_{seed}.pt')
    if not os.path.exists(c):
        n, r = (int(len(ex) * share), random.Random(seed))
        z = lambda s: ' '.join(s.split())
        no, one, Z = ({z(q) for k in ('mdev', 'm500') for q, _ in E[k]}, re.compile('-?[\\d,]+'), ([], []))
        src = [x for x in json.load(open(sorted(glob.glob(os.path.join(BASE, 'x', 'm_meta', '*')))[0])) if x['type'].startswith('MATH')]
        r.shuffle(src)
        for x in src:
            w, m, v = x['response'].rpartition('The answer is: ')
            v = v.strip()
            j = int(bool(one.fullmatch(v)))
            if len(Z[j]) >= n or not m or (not v) or ('\n' in v) or (z(x['original_question']) in no) or (z(x['query']) in no):
                continue
            e = encode(tok, x['query'], f'{w.rstrip()}\n#### {v}\nThe answer is: {v}', 512)
            if e:
                Z[j].append(e)
        assert len(Z[0]) == len(Z[1]) == n, (len(Z[0]), len(Z[1]), n)
        torch.save((r.sample(range(len(ex)), n), Z), c + '.tmp')
        os.replace(c + '.tmp', c)
    P, Z = torch.load(c, weights_only=False)
    out = list(ex)
    for p, e in zip(P, Z[kind - 1]):
        out[p] = e
    return out

def short(tok, ex):
    out, n = ([], 0)
    for i, _ in ex:
        p, m, a = tok.decode(i[:-1]).partition('\n\n### Response:\n')
        z = re.sub('\\s*####[^\\n]*\\n(The answer is:[^\\n]*)$', '\\n\\1', a)
        n += z != a
        out.append(encode(tok, p.split('### Instruction:\n', 1)[1], z))
    assert n == len(ex) and all(out), (n, len(ex))
    return out

def thin(tok, ex, kind, seed):
    r, out = (random.Random(seed), [])
    for i, b in ex:
        k = tail(tok, i, b)
        if kind == 2:
            z = range(b, min(k) if k else len(i) - 1)
            k = r.sample(z, min(len(k), len(z)))
        out.append((i, b, k))
    return out

def pack(ex):
    T = max((len(e[0]) for g in ex for e in g))
    n = sum((len(g) for g in ex))
    ids, w, r = (torch.zeros(n, T, dtype=torch.long), torch.zeros(n, T), 0)
    for g in ex:
        c = sum((len(i) - b - sum(map(len, k)) for i, b, *k in g))
        for i, b, *k in g:
            ids[r, :len(i)] = torch.tensor(i)
            w[r, b - 1:len(i) - 1] = 1.0 / c
            for q in k:
                w[r, [j - 1 for j in q]] = 0.0
            r += 1
    return (ids.to(DEV, non_blocking=True), w.to(DEV, non_blocking=True))

def ce(m, x, ids, w):
    k = w > 0
    return (F.cross_entropy(m.lm_head(x[k]).float(), ids.roll(-1, 1)[k], reduction='none') * w[k]).sum()

def deep(m, X, ids, w, arm, n=None):
    k = w > 0
    y, v, row = (ids.roll(-1, 1)[k], w[k], k.nonzero()[:, 0])
    e = torch.stack([F.cross_entropy(m.lm_head(x[k]).float(), y, reduction='none') for x in X])
    if arm == 'ds':
        return (e.mean(0) * v).sum()
    q = torch.zeros(len(X), len(ids), device=e.device).index_add_(1, row, e.detach()) / k.sum(1).clamp(min=1)
    b = q.argmin(0)
    if n is not None:
        n.index_add_(0, b, torch.ones_like(b, dtype=n.dtype))
    return (e.gather(0, b[row][None])[0] * v).sum()

def draw(g, low=1):
    return max(low, min(16, round(math.exp(1.7 + 0.4 * float(torch.randn((), generator=g))))))
PARTS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

def views(ids, w, rows, gen):
    g = torch.zeros(4, 4 * len(rows))
    for j in range(len(rows)):
        for v, k in enumerate(torch.randperm(3, generator=gen)[:2].tolist()):
            for u, on in enumerate(PARTS[k]):
                g[list(on), 4 * j + 2 * v + u] = 2.0
    i = torch.tensor(rows, device=ids.device).repeat_interleave(4)
    return (ids[i], w[i], g)

def extra(m, x, ids, w, arm):
    out = []
    for j in range(0, len(ids), 4):
        k = w[j] > 0
        z = torch.stack([m.lm_head(x[j + v][k]).float() for v in range(4)])
        if arm == 'pair':
            out.append(((z[0] + z[1]) / 2 - (z[2] + z[3]) / 2).var(-1, unbiased=False).mean())
        elif arm == 'view':
            y = ids[j].roll(-1)[k]
            out.append(sum((F.cross_entropy(z[v], y) for v in range(4))) / 4)
        else:
            q = z.log_softmax(-1)
            out.append(sum((((q[a].exp() - q[a + 1].exp()) * (q[a] - q[a + 1])).sum(-1).mean() / 2 for a in (0, 2))) / 2)
    return torch.stack(out).mean()

@torch.no_grad()
def probe(m, ctx, ex, n=96):
    ce_, var, t = (0.0, 0.0, 0)
    for i, b in ex[-n:]:
        ids = torch.tensor([i], device=DEV)
        g = torch.zeros(4, 7, device=DEV)
        g[:, 6] = 1.0
        for v, on in enumerate((o for P in PARTS for o in P)):
            g[list(on), v] = 2.0
        z = m.lm_head(fwd(m, ids.expand(7, -1), ctx, g)[-1][:, b - 1:-1]).float()
        M = (z[0:6:2] + z[1:6:2]) / 2
        var += float(sum(((M[a] - M[c]).var(-1, unbiased=False).sum() for a, c in ((0, 1), (0, 2), (1, 2)))) / 3)
        ce_ += float(F.cross_entropy(z[6], ids[0, b:], reduction='sum'))
        t += len(i) - b
    return {'ce_all_on': round(ce_ / t, 4), 'pairing_spread': round(var / t, 8), 'tokens': t}

def train(m, ctx, par, ex, arm, lr, seed, steps, half=None, lam=1.0, micro=8, acc=4, p=0.5):
    opt = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0, fused=DEV != 'cpu')
    order = torch.randperm(len(ex), generator=torch.Generator().manual_seed(seed)).tolist()
    mg, warm, t0, tot, L = (torch.Generator().manual_seed(seed + 1), max(1, int(0.03 * steps)), time.time(), 0.0, [])
    eg, pen = (torch.Generator().manual_seed(seed + 2), 0.0)
    ctx['n'], lg, n0, seen = (torch.zeros(m.n_loops, device=DEV), torch.Generator().manual_seed(seed + 3), m.n_loops, 0)
    pg = torch.Generator().manual_seed(seed + 4)
    for s in range(steps):
        f = (s + 1) / warm if s < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm))))
        for q in opt.param_groups:
            q['lr'] = lr * f
        G = [[ex[order[(s * micro * acc + a * micro + j) % len(order)]] for j in range(micro)] for a in range(acc)]
        M = [(torch.rand(m.n_loops, micro, generator=mg) >= p).float() / (1 - p) for _ in G] if arm not in ('plain', 'tail', 'tail2', 'ds', 'bod', 'ind', 'rl', 'vr', 'st', 'rd') else None
        opt.zero_grad(set_to_none=True)
        if arm in ('rl', 'st', 'rd'):
            m.n_loops = draw(lg, 2 if arm == 'rd' else 1)
        seen += m.n_loops
        for c in range(0, acc, FUSE):
            ids, w = pack(G[c:c + FUSE])
            g = None if M is None else torch.cat(M[c:c + FUSE], 1).to(DEV)
            if arm in ('pair', 'view', 'agree'):
                n0, rows = (len(ids), [a * micro + int(torch.randint(micro, (1,), generator=eg)) for a in range(len(ids) // micro)])
                i2, w2, g2 = views(ids, w, rows, eg)
                x = fwd(m, torch.cat([ids, i2]), ctx, torch.cat([g, g2.to(DEV)], 1))[-1]
                e = extra(m, x[n0:], i2, w2, arm) * len(rows) / acc
                l = ce(m, x[:n0], ids, w) / acc
                pen = pen + e.detach()
                (l + lam * e).backward()
                tot = tot + l.detach()
                continue
            if arm in ('rl', 'st', 'rd'):
                k = max(1, 4 * len(ids) // (m.n_loops + 3 * (arm == 'st')))
                n = torch.tensor([len(e[0]) for z in G[c:c + FUSE] for e in z], device=DEV)
                for a, b, o in zip(ids.split(k), w.split(k), n.split(k)):
                    x = fwd(m, a, ctx)[-1]
                    l = ce(m, x, a, b) / acc
                    if arm == 'st':
                        e = slope(m, x, torch.arange(a.shape[1], device=DEV)[None] < o[:, None], pg) / (micro * acc)
                        pen = pen + e.detach()
                        (0.9 * l + 0.1 * e).backward()
                    else:
                        l.backward()
                    tot = tot + l.detach()
                continue
            X = fwd(m, ids, ctx, g)
            l = (deep(m, X, ids, w, arm, ctx['n']) if arm in ('ds', 'bod') else ce(m, X[-1], ids, w)) / acc
            l.backward()
            tot = tot + l.detach()
        n = torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        if half and s + 1 == steps // 2:
            torch.save([p.detach().cpu() for p in par], half + '.tmp')
            os.replace(half + '.tmp', half)
        if (s + 1) % 100 == 0 or s + 1 == steps:
            k = 100 if (s + 1) % 100 == 0 else (s + 1) % 100
            v = float(tot) / k
            if not math.isfinite(v + float(n)):
                raise SystemExit('loss or gradient is not finite')
            u = float(pen) / k
            L.append([round(v, 4), round(u, 5), *(ctx['n'].tolist() if arm == 'bod' else [seen / k] if arm in ('rl', 'st', 'rd') else [])])
            seen = 0
            if arm == 'bod':
                log(f"  rows per loop so far {ctx['n'].tolist()}")
            tot = pen = 0.0
            log(f'  step {s + 1}/{steps} loss {v:.4f} extra {u:.5f} {time.time() - t0:.0f}s left {(time.time() - t0) / (s + 1) * (steps - s - 1) / 60:.0f} min')
    m.n_loops = n0
    return (L, round(time.time() - t0))

@torch.no_grad()
def write(m, P, cap, stop, rows=None):
    c, el = (m.c, torch.finfo(m.embed_tokens.weight.dtype).bits // 8)
    slots = KV_GB * 1000000000.0 / (2 * c['num_key_value_heads'] * c['head_dim'] * m.n_layers * m.n_loops * el)
    R, st, t0, shown = ([[] for _ in P], torch.tensor(sorted(stop), device=DEV), time.time(), time.time())
    todo = sorted(range(len(P)), key=lambda i: -len(P[i]))
    while todo:
        n = lambda i: len(P[i]) + len(R[i])
        todo.sort(key=lambda i: -n(i))
        k = min(len(todo), rows or max(1, int(slots / (n(todo[0]) + GROW))))
        J, todo = (todo[:k], todo[k:])
        S = min(GROW, max((cap - len(R[i]) for i in J)))
        T = n(J[0])
        ids = torch.tensor([[0] * (T - n(i)) + P[i] + R[i] for i in J], device=DEV)
        ok = torch.zeros(k, T + S, dtype=torch.bool, device=DEV)
        ok[:, T:] = True
        for r, i in enumerate(J):
            ok[r, T - n(i):T] = True
        pos = (ok[:, :T].long().cumsum(1) - 1).clamp(min=0)
        C, live, out, nx = (m.new_cache(k, T + S, DEV, m.embed_tokens.weight.dtype), torch.ones(k, dtype=torch.bool, device=DEV), [], pos[:, -1] + 1)
        x = m.step(ids, pos, C, 0, ok)[0][-1]
        for s in range(S):
            t = torch.where(live, m.lm_head(x[:, -1]).float().argmax(-1), -1)
            out.append(t)
            live = live & ~torch.isin(t, st)
            if s == S - 1 or (s % 16 == 15 and (not bool(live.any()))):
                break
            x = m.step(t.clamp(min=0)[:, None], nx[:, None], C, T + s, ok)[0][-1]
            nx = nx + 1
        del C, x
        for i, o, l in zip(J, torch.stack(out, 1).tolist(), live.tolist()):
            R[i] = (R[i] + [v for v in o if v >= 0])[:cap]
            if l and len(R[i]) < cap:
                todo.append(i)
        if time.time() - shown > 120:
            shown = time.time()
            log(f'  writing: {len(P) - len(todo)}/{len(P)} finished, {sum(map(len, R))} tokens, last round {k} rows, {shown - t0:.0f}s')
    return R

@torch.no_grad()
def off(m, ctx, P, R, k=48):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    n = bad = 0
    with sdpa_kernel(SDPBackend.MATH):
        for i in sorted(range(len(P)), key=lambda i: h('c', i))[:k]:
            y = R[i][:400]
            L = m.lm_head(fwd(m, torch.tensor([P[i] + y], device=DEV), ctx)[-1][0, len(P[i]) - 1:-1]).float()
            n, bad = (n + len(y), bad + int((L.max(-1).values - L.gather(1, torch.tensor(y, device=DEV)[:, None])[:, 0] > 0.5).sum()))
    return (bad, n)

def number(a):
    m = re.fullmatch('\\s*(-?[\\d,]*\\.?\\d+)\\.?\\s*(\\([^)]*\\))?\\s*', str(a))
    return m and m.group(1).replace(',', '')

def more(X, E):
    import pandas as pd
    has = lambda *D: all((glob.glob(os.path.join(BASE, 'x', d, '*')) for d in D))
    rd = lambda d: json.load(open(X(d), encoding='utf-8'))
    R, T = ({}, ('t_alg', 't_cou', 't_geo', 't_int', 't_num', 't_prealg', 't_precal'))
    if has(*T):
        old = {' '.join(q.split()) for s in ('m500', 'mdev') for q, _ in E[s]}
        W = [(r['problem'], r['solution']) for d in T for r in pd.read_parquet(X(d)).to_dict('records')]
        R['mt'] = sorted((r for r in W if ' '.join(r[0].split()) not in old and '\\boxed' in r[1]), key=lambda r: h('mt', r[0]))
    if has('t_gp'):
        R['gp'] = [(r['question'], number(r['answer'])) for r in map(json.loads, open(X('t_gp'), encoding='utf-8'))]
    if has('t_sv1', 't_sv2'):
        R['sv'] = [(r['Body'].strip().rstrip('.') + '. ' + r['Question'].strip(), number(r['Answer'])) for d in ('t_sv1', 't_sv2') for r in rd(d)]
    if has('t_as'):
        R['as'] = [(r['body'].strip() + ' ' + r['question'].strip(), number(r['answer'])) for r in pd.read_parquet(X('t_as')).to_dict('records')]
    if has('t_ma1', 't_ma2'):
        R['ma'] = [(r['question'].strip(), number(r['final_ans'])) for d in ('t_ma1', 't_ma2') for r in rd(d)]
    for s in R:
        R[s] = list({' '.join(q.split()): (q, a) for q, a in R[s] if a}.values())[:1500 if s == 'mt' else None]
    return R

def data(tok, limit):
    import pandas as pd
    X = lambda d: sorted(glob.glob(os.path.join(BASE, 'x', d, '*')))[0]
    os.makedirs(os.path.join(OUT, 'big'), exist_ok=True)
    c = os.path.join(OUT, 'big', f'train_{limit}.pt')
    if not os.path.exists(c):
        t0, n, rows, need = (time.time(), limit or 100000, [], 500)
        src = [r for r in json.load(open(X('m_meta'))) if 'GSM' in r['type']]
        for a in range(0, len(src), 4096):
            B = src[a:a + 4096]
            Z = tok([HEAD.format(q=r['query']) + '\n ' + r['response'] for r in B])['input_ids']
            rows += [r for r, z in zip(B, Z) if len(z) < 512]
            if len(rows) >= n + need:
                break
        assert len(rows) >= n + need
        ex = [e for e in (encode(tok, r['query'], r['response']) for r in rows[:n]) if e]
        torch.save((ex, [(r['query'], r['response'].split('The answer is: ')[-1].strip()) for r in rows[n:n + need]]), c + f'.{os.getpid()}')
        os.replace(c + f'.{os.getpid()}', c)
        log(f'data: {len(ex)} examples, {sum((len(i) for i, _ in ex)) / len(ex):.0f} tokens on average, {time.time() - t0:.0f}s')
    ex, dev = torch.load(c, weights_only=False)
    E = {'dev': dev, 'gsm': [(r['question'], r['answer'].split('#### ')[1].replace(',', '')) for r in pd.read_parquet(X('m_gsm')).to_dict('records')], 'm500': [(r['problem'], r['answer']) for r in map(json.loads, open(X('m_500'), encoding='utf-8'))]}
    M = []
    for d in ('h_alg', 'h_cou', 'h_geo', 'h_int', 'h_num', 'h_prealg', 'h_precal'):
        if glob.glob(os.path.join(BASE, 'x', d, '*')):
            M += [(r['problem'], r['solution']) for r in pd.read_parquet(X(d)).to_dict('records')]
    test = {q.strip() for q, _ in E['m500']}
    E['mdev'] = sorted((r for r in M if r[0].strip() not in test), key=lambda r: h('mdev', r[0]))[:1000]
    E.update(more(X, {**E, 'mdev': M}))
    return (ex, {k: v[:limit] if limit else v for k, v in E.items()})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--lr', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--loops', default='4')
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--rows', type=int, default=0)
    ap.add_argument('--scales', default='1')
    ap.add_argument('--tl', type=int, default=4)
    ap.add_argument('--thin', type=int, default=0)
    ap.add_argument('--cut', type=int, default=0)
    ap.add_argument('--mix', type=int, default=0)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--half', type=int, default=0)
    ap.add_argument('--sets', default='gsm,m500,dev,mdev')
    a = ap.parse_args()
    from transformers import AutoTokenizer
    MD, K = (os.path.join(BASE, 'models', a.model), os.path.join(OUT, 'k', a.model))
    os.makedirs(K, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'big', a.model), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MD)
    ex, E = data(tok, a.limit)
    if a.model != 'ouro14' and os.path.isdir(os.path.join(BASE, 'models/ouro14')):
        t2 = AutoTokenizer.from_pretrained(os.path.join(BASE, 'models/ouro14'))
        assert t2.get_vocab() == tok.get_vocab() and t2.eos_token_id == tok.eos_token_id and all((tok(q)['input_ids'] == t2(q)['input_ids'] for q, _ in E['dev'][:200])), 'tokenizers differ'
    m = Core.load(MD, dtype=torch.bfloat16 if DEV != 'cpu' else torch.float32, device=DEV, n_loops=a.tl)
    m.requires_grad_(False)
    hold, ex = (ex, ex[:a.rows] if a.rows else ex)
    if a.mix:
        ex = mix(tok, ex, E, a.mix, a.seed)
        log(f'mixed rows {a.mix}: {sum((x is not y for x, y in zip(ex, hold)))} of {len(ex)}')
    if a.cut:
        ex = short(tok, ex)
    if a.thin:
        ex = thin(tok, ex, a.thin, a.seed)
        log(f'left out of the loss: {sum((len(k) for _, _, k in ex))} of {sum((len(i) - b for i, b, _ in ex))} targets, {sum((not k for _, _, k in ex))} examples without any')
    ctx, name, info = ({}, 'base' if a.arm == 'base' else f"{a.arm}{('' if a.lam == 1 else format(a.lam, 'g'))}{('' if a.lr == (5e-05 if a.arm == 'drop' else 0.0002) else 'lr' + format(a.lr, 'g'))}{('-' + str(a.rows) if a.rows else '')}{('' if a.tl == 4 else f'-L{a.tl}')}{(f'-t{a.thin}' if a.thin else '')}{(f'-c{a.cut}' if a.cut else '')}{(f'-m{a.mix}' if a.mix else '')}{(f'-r{a.rep}' if a.rep else '')}_{a.seed}", {'arm': a.arm, 'lr': a.lr, 'seed': a.seed, 'lam': a.lam, 'rows': a.rows})
    if a.arm != 'base':
        ctx, par = add(m, a.seed, a.arm in ('vr', 'vd'), a.arm == 'rd')
        ctx['tail'] = {'tail': 1, 'tail2': 2}.get(a.arm, 0)
        ctx['ind'] = a.arm == 'ind'
        W = os.path.join(OUT, 'big', a.model, name + '.pt')
        if os.path.exists(W):
            S, info = torch.load(W, weights_only=False)
            with torch.no_grad():
                [p.copy_(s) for p, s in zip(par, S)]
        else:
            L, sec = train(m, ctx, par, ex, a.arm, a.lr, a.seed, math.ceil(len(ex) / 32), W[:-3] + '_half.pt', a.lam)
            info = {**info, 'loss': L, 'sec': sec, 'peak_gb': round(torch.cuda.max_memory_allocated() / 1000000000.0, 1) if DEV != 'cpu' else 0, 'loops': a.tl, 'probe': probe(m, ctx, hold) if a.tl == 4 and a.arm[:4] != 'tail' and (a.arm != 'ind') else None}
            log(f"{name} {info['probe']} peak {info['peak_gb']} GB, {sec}s")
            torch.save(([p.detach().cpu() for p in par], info), W + '.tmp')
            os.replace(W + '.tmp', W)
    if a.half:
        with torch.no_grad():
            [p.copy_(s) for p, s in zip(par, torch.load(W[:-3] + '_half.pt'))]
        name += '_half'
    m.requires_grad_(False)
    stop = {tok.eos_token_id} | {i for t, i in tok.get_vocab().items() if any((s in tok.decode([i]) for s in STOPS))}
    assert a.arm[:4] != 'tail' and a.arm != 'ind' or not a.sets
    for c, d in ((c, int(d)) for c in a.scales.split(',') for d in a.loops.split(',')):
        for x in m.modules():
            if isinstance(x, Lora):
                x.scale = 2.0 * float(c)
        for s in filter(None, a.sets.split(',')):
            f = os.path.join(K, f"{name}{('' if c == '1' else '_x' + c)}_{s}_{d}.jsonl")
            if os.path.exists(f):
                continue
            m.n_loops, t0 = (d, time.time())
            P = [tok(HEAD.format(q=q) + " Let's think step by step.", add_special_tokens=False)['input_ids'] for q, _ in E[s]]
            R = write(m, P, 24 if a.limit else CAP[s], stop)
            b, n = off(m, ctx, P, R)
            log(f'{name} x{c} {s} loops {d}: tokens {sum(map(len, R)) / len(R):.0f}, off the one-pass choice {b}/{n}, {time.time() - t0:.0f}s')
            if b > 0.003 * n:
                raise SystemExit('written tokens are not the top choice')
            rows = [{'i': i, 'gold': g, 'text': tok.decode([t for t in r if t != tok.eos_token_id], skip_special_tokens=True), 'n': len(r), 'end': bool(r) and r[-1] in stop, **({'info': info, 'off': [b, n]} if i == 0 else {})} for i, ((_, g), r) in enumerate(zip(E[s], R))]
            with open(f + '.tmp', 'w') as g:
                g.write(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in rows)))
            os.replace(f + '.tmp', f)
    log('all done')
if __name__ == '__main__':
    main()
