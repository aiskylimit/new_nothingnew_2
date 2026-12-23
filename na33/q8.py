import argparse, glob, json, os, time
import numpy as np
import torch
from common import BASE, OUT, finalize, h, load_tok, model_path, out_ok, write_json
from q6 import PASS, Edits, Net, pad, seq_lp
CK = (1, 2, 3, 4, 5, 7, 10, 20)
SKIP, N = 256, int(os.environ.get('LP_N', '512'))
CTX = ('', 'Here is some background. ')
GT = int(os.environ.get('LP_GT', '4000'))
ARMS = [('key', 'all'), ('key', 'pre'), ('key', 'first'), ('key', 'last'), ('free', 'all'), ('free', 'first')]
ON = dict(PASS, pre=PASS['all'])


class Fixed(Edits):
    """rank-one change with a given input direction; only the output vector is fitted, in units of scale"""

    def __init__(self, net, layer, v, scale):
        super().__init__(net, layer, len(v), net.L[layer][1].down_proj.in_features, net.dim, 0)
        self.v.data, self.v.requires_grad, self.scale = v.float(), False, scale.float()

    def hook(self, mod, inp, out):
        if self.own is None or self.net.st.u not in self.net.st.on:
            return out
        s = torch.einsum('btd,bd->bt', inp[0].float(), self.v[self.own])
        return out + ((s * self.scale[self.own][:, None])[..., None] * self.u[self.own][:, None]).to(out.dtype)


class Grab:
    """inputs of down_proj at the given layers, by (layer, pass)"""

    def __init__(self, net, layers, fn):
        self.h = [net.L[l][1].down_proj.register_forward_pre_hook(lambda m, i, l=l: fn(l, net.st.u, i[0])) for l in layers]

    def close(self):
        [x.remove() for x in self.h]


@torch.no_grad()
def second_moment(net, tok, layers, pre):
    import pandas as pd
    t = pd.read_parquet(sorted(glob.glob(os.path.join(BASE, 'x', 's_boolq', '*.parquet')))[0])['passage'].drop_duplicates().tolist()
    t = sorted(t, key=lambda s: h('cv', s))[:int(os.environ.get('LP_CV', '1500'))]
    X = [pre + tok(s, add_special_tokens=False)['input_ids'][:128] for s in t]
    d = net.L[0][1].down_proj.in_features
    M = {(l, u): torch.zeros(d, d, device=net.dev) for l in layers for u in range(1, net.D + 1)}
    n, st = 0, {}

    def fn(l, u, x):
        z = x[st['ok']].float()
        M[l, u].addmm_(z.T, z)
    g = Grab(net, layers, fn)
    b = max(1, min(32, net.tokens // 160))
    for i in range(0, len(X), b):
        ids, ok, pos = pad(X[i:i + b], net.dev)
        st['ok'] = ok & (pos > 0)
        n += int(st['ok'].sum())
        net.run(ids, ok, pos)
    g.close()
    return {k: (v / n).cpu() for k, v in M.items()}, n


@torch.no_grad()
def keys(net, seqs, at, layers):
    """input of down_proj at position at[j] of sequence j: {(layer, pass): (len(seqs), d)}"""
    R, st = {}, {}
    g = Grab(net, layers, lambda l, u, x: R.setdefault((l, u), []).append(x[st['r'], st['p']].float()))
    b = max(1, min(256, net.tokens // max(map(len, seqs))))
    for i in range(0, len(seqs), b):
        ids, ok, pos = pad(seqs[i:i + b], net.dev)
        st['r'] = torch.arange(len(ids), device=net.dev)
        st['p'] = torch.tensor([ids.shape[1] - len(s) + p for s, p in zip(seqs[i:i + b], at[i:i + b])], device=net.dev)
        net.run(ids, ok, pos)
    g.close()
    return {k: torch.cat(v) for k, v in R.items()}


def direction(M, K, layer, arm, D, ridge=0.01):
    """v = C^-1 k / (k' C^-1 k): response 1 at the key, small on ordinary text"""
    us = {'first': [1], 'last': [D], 'pre': [1], 'all': range(1, D + 1)}[arm]
    k = torch.stack([K[layer, u] for u in us]).mean(0).double()
    cs = us if arm in ('first', 'last') else range(1, D + 1)
    C = torch.stack([M[layer, u] for u in cs]).mean(0).to(k.device).double()
    C = C + ridge * C.diagonal().mean() * torch.eye(len(C), device=C.device, dtype=C.dtype)
    v = torch.linalg.solve(C, k.T).T
    return (v / (v * k).sum(1, keepdim=True)).float(), k.float()


def fit(net, E, it, ow, lr, steps, each):
    ps = [p for p in (E.u, E.v) if p.requires_grad]
    opt = torch.optim.Adam(ps, lr=lr)
    order = sorted(range(len(it)), key=lambda j: len(it[j][0]) + len(it[j][1]))
    ch, cur = [], []
    for j in order:
        if cur and (len(cur) + 1) * (len(it[j][0]) + len(it[j][1])) > GT:
            ch.append(cur); cur = []
        cur.append(j)
    ch.append(cur)
    for s in range(steps):
        for p in ps:
            p.grad = None
        for c in ch:
            lp = seq_lp(net, E, [it[j] for j in c], [ow[j] for j in c], grad=True)
            (-(lp * (lp < -0.05)).sum()).backward()
        opt.step()
        each(s + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--lr', type=float, default=0.4)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    path = lambda n: os.path.join(OUT, 'e', a.model, n + '.npz')
    inp = [os.path.join(BASE, 'x', 'cf', 'counterfact.json')]
    net = Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    pre = [] if not net.loop else [0] if tok.bos_token_id is None else [tok.bos_token_id]
    C = sorted(json.load(open(inp[0])), key=lambda r: h('cf', r['case_id']))[:max(3000, 0) if N > 64 else 600]
    net.st.on = ()
    zero = Edits(net, 0, 1, net.L[0][1].down_proj.in_features, net.dim, 0)
    s = seq_lp(net, zero, [(pre + enc(r['requested_rewrite']['prompt'].format(r['requested_rewrite']['subject'])), enc(' ' + r['requested_rewrite'][w]['str'])) for r in C for w in ('target_new', 'target_true')], [0] * (2 * len(C)))
    zero.h.remove()
    S, bad = [], 0
    for c in [c for c in range(len(C)) if s[2 * c + 1][-1] > s[2 * c][-1]][SKIP if N > 64 else 0:]:
        q = C[c]['requested_rewrite']
        k = []
        for x in CTX:
            t = x + q['prompt'].format(q['subject'])
            f, p = pre + enc(t), pre + enc(t[:t.index(q['subject'], len(x)) + len(q['subject'])])
            k.append((f, len(p) - 1) if f[:len(p)] == p else None)
        if None in k:
            bad += 1
            continue
        S.append((c, k))
        if len(S) == N:
            break
    log(f'{len(S)} edits, {bad} skipped (subject boundary inside a token)')
    items, key, ow = [], [], []
    for i, (c, _) in enumerate(S):
        r = C[c]; q = r['requested_rewrite']
        for kind, L in (('direct', [q['prompt'].format(q['subject'])]), ('para', r['paraphrase_prompts']), ('near', r['neighborhood_prompts'])):
            for j, p in enumerate(L):
                for w in ('target_new', 'target_true'):
                    items.append((pre + enc(p), enc(' ' + q[w]['str']))); key.append((r['case_id'], kind, j, w[7:])); ow.append(i)
    write_json(os.path.join(OUT, 'e', a.model, 'items.json'), [k[:3] for k in key[::2]])
    n = len(net.L)
    layers = sorted({n // 4, n // 2, 3 * n // 4} | (set() if net.loop else {n // 8}))
    M, nt = second_moment(net, tok, layers, pre)
    K2 = keys(net, [f for _, k in S for f, _ in k], [p for _, k in S for _, p in k], layers)
    K = {q: v.view(len(S), len(CTX), -1).mean(1) for q, v in K2.items()}
    torch.cuda.empty_cache()
    log(f'second moment from {nt} tokens')
    fits = [(f, enc(' ' + C[c]['requested_rewrite']['target_new']['str'])) for c, k in S for f, _ in k]
    fow = [i for i in range(len(S)) for _ in CTX]
    base = None
    for layer in layers:
        for kind, arm in (ARMS if net.loop else [('key', 'all'), ('free', 'all')]):
            name = f'L{layer}_{kind}-{arm}'
            if out_ok(path(name), inp, vars(a)):
                continue
            t0, rows = time.time(), {}
            net.st.on = ON[arm] if net.loop else (1,)
            if kind == 'free':
                E, fi, fo, lr = Edits(net, layer, len(S), net.L[layer][1].down_proj.in_features, net.dim, 23), fits[::len(CTX)], fow[::len(CTX)], 0.02
            else:
                v, k = direction(M, K, layer, arm, net.D)
                sc = net.L[layer][1].down_proj(k.to(net.dtype)).float().pow(2).mean(1).sqrt()
                E, fi, fo, lr = Fixed(net, layer, v, sc), fits, fow, a.lr

            def ev(step):
                global_base = base if step == 0 and base is not None else None
                with torch.no_grad():
                    R = global_base or seq_lp(net, E, items, ow)
                x = np.array(R)
                rows[step] = (x[::2] - x[1::2]).astype(np.float16)
                return R
            base = ev(0)
            fit(net, E, fi, fo, lr, CK[-1], lambda t: ev(t) if t in CK else None)
            E.h.remove()
            os.makedirs(os.path.dirname(path(name)), exist_ok=True)
            np.savez(path(name)[:-4] + '.tmp.npz', steps=np.array(sorted(rows)), margin=np.stack([rows[x] for x in sorted(rows)])); os.replace(path(name)[:-4] + '.tmp.npz', path(name))
            finalize(path(name), inp, vars(a), rows=len(items), sec=round(time.time() - t0, 1))
            log(f'{name}: {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
