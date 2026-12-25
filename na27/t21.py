"""usage: t21.py --model <name> [--limit n]   train one small map per seed, then score fixed test sets"""
import argparse, json, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import q6
from common import OUT, load_tok, model_path
SITE, SEEDS = {'ouro14': 6, 'ouro26': 12}, (71, 72)
STEPS, BS, LMAX, LR, N = 2000, 16, 40, 1e-3, 500
TB, EB = int(os.environ.get('LP_TB', '5000')), int(os.environ.get('LP_EB', '40000'))
HEAD = 'Here is a short program. Each line assigns a value to a variable.\n'
WORDS = 'apple pear lemon grape bread cheese river stone chair table horse tiger eagle shark piano guitar hammer bottle window garden forest desert island mountain silver copper paper pencil basket blanket candle ladder mirror pillow rocket saddle ticket tunnel wagon whale'.split()
log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)


def pools(tok):
    one = lambda s: len(tok(s, add_special_tokens=False)['input_ids']) == 1
    A = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    c = list(A) + list(A.lower()) + [x + y for x in A for y in A] + [x + y for x in A.lower() for y in A.lower()]
    base = len(tok('\nA = B\n', add_special_tokens=False)['input_ids'])
    ok = [x for x in c if one(x) and one(' ' + x) and len(tok(f'\n{x} = {x}\n', add_special_tokens=False)['input_ids']) == base]
    return ok, [w for w in WORDS if one(' ' + w)]


def make(g, names, words, c, d):
    """c groups of d lines, grouped by level; returns what is needed to write any variant"""
    v = g.sample(names, c * d)
    v = [v[i * d:(i + 1) * d] for i in range(c)]
    return {'v': v, 'w': g.sample(words, c), 't': g.randrange(c), 'ord': [g.sample(range(c), c) for _ in range(d)], 'rank': g.sample(range(c), c)}


def text(p, keep=None):
    """keep = number of other groups left linked line by line; the rest point to their first line"""
    v, t = p['v'], p['t']
    oth = [i for i in p['rank'] if i != t]
    flat = set(oth[keep:]) if keep is not None else set()
    s = [f"{v[i][l]} = {p['w'][i] if l == 0 else v[i][0 if i in flat else l - 1]}" for l, o in enumerate(p['ord']) for i in o]
    return HEAD + '\n'.join(s) + f'\nprint({v[t][-1]})\nOutput:'


def solve(s):
    """literal interpreter, for the checks"""
    e, q = {}, None
    for l in s[len(HEAD):].split('\n'):
        if ' = ' in l:
            a, b = l.split(' = ')
            assert a not in e
            e[a] = e.get(b, b)
        elif l.startswith('print('):
            q = e[l[6:-1]]
    return q


class Map(nn.Module):

    def __init__(self, n, seed, dev, r=8):
        super().__init__()
        self.A = nn.Parameter((torch.randn(r, n, generator=torch.Generator().manual_seed(seed)) * n ** -0.5).to(dev))
        self.B, self.s = nn.Parameter(torch.zeros(n, r, device=dev)), nn.Parameter(torch.ones((), device=dev))

    def forward(self, x):
        y = x.float()
        return (self.s * y + F.linear(F.linear(y, self.A), self.B)).to(x.dtype)


def packs(P, order, budget, cap=512):
    i = 0
    while i < len(order):
        n = max(1, min(cap, budget // len(P[order[i]])))
        yield order[i:i + n]
        i += n


def last(net, ps, d=4):
    return net.head(net.run(*q6.pad(ps, net.dev), loops=d)[-1][:, -1]).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    K = os.path.join(OUT, 'k', a.model)
    os.makedirs(K, exist_ok=True)
    net, tok = q6.Net(a.model, 'cuda', torch.bfloat16), load_tok(model_path(a.model))
    names, words = pools(tok)
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    wid = {w: enc(' ' + w)[0] for w in words}
    log(f'{len(names)} names {len(words)} words')
    lens = (6, 8) if a.limit else (24, 48, 64)
    assert len(words) >= 20 and len(names) >= 4 * max(lens)
    g, T = random.Random(2101), []
    for d in lens:
        for i in range(a.limit or N):
            p = make(g, names, words, 4, d)
            for k in (0, 1, 2, 3):
                s = text(p, k)
                T.append(({'d': d, 'i': i, 'k': k, 'c': 4, 'gold': p['w'][p['t']], 'opt': p['w']}, s))
        for i in range((a.limit or N) // 2):
            p = make(g, names, words, 2, d)
            T.append(({'d': d, 'i': i, 'k': -1, 'c': 2, 'gold': p['w'][p['t']], 'opt': p['w']}, text(p)))
    P = [enc(s) for _, s in T]
    n4 = {}
    for (m, s), ids in zip(T, P):
        assert solve(s) == m['gold']
        if m['c'] == 4:
            assert n4.setdefault((m['d'], m['i']), len(ids)) == len(ids)
    order = sorted(range(len(P)), key=lambda j: -len(P[j]))
    log(f'test items {len(P)}, tokens max {len(P[order[0]])}')
    hold = {}
    net.m.layers[SITE[a.model]].register_forward_pre_hook(lambda m, x: (hold['f'](x[0]),) + x[1:] if hold.get('f') else None)

    @torch.no_grad()
    def score(name, extra):
        t0, R = time.time(), [None] * len(P)
        for J in packs(P, order, EB):
            L = last(net, [P[j] for j in J]).cpu()
            top = L.argmax(-1).tolist()
            for r, j in enumerate(J):
                o = T[j][0]['opt']
                R[j] = {**T[j][0], 'lo': [round(L[r, wid[w]].item(), 3) for w in o], 'exact': top[r] == wid[T[j][0]['gold']]}
        f = os.path.join(K, name + '.jsonl')
        with open(f + '.tmp', 'w') as h:
            h.write(json.dumps(extra) + '\n' + ''.join(json.dumps(r) + '\n' for r in R))
        os.replace(f + '.tmp', f)
        ok = {}
        for r in R:
            ok.setdefault((r['d'], r['k']), []).append(r['opt'][max(range(len(r['lo'])), key=r['lo'].__getitem__)] == r['gold'])
        log(f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')
        log(name + ' ' + ' '.join(f'{d}/{k}:{sum(v) / len(v):.3f}' for (d, k), v in sorted(ok.items())) + f' {time.time() - t0:.0f}s')
    if not os.path.exists(os.path.join(K, 'base.jsonl')):
        score('base', {})
    steps, lmax = (3, 5) if a.limit else (STEPS, LMAX)
    for seed in SEEDS[:1] if a.limit else SEEDS:
        if os.path.exists(os.path.join(K, f's{seed}.jsonl')):
            continue
        g, f = random.Random(seed), Map(net.dim, seed, net.dev)
        opt, t0, run, hold['f'] = torch.optim.AdamW(f.parameters(), lr=LR, weight_decay=0.0), time.time(), [], f
        for st in range(steps):
            B = [make(g, names, words, g.randint(2, 4), g.randint(1, lmax)) for _ in range(BS)]
            ids, y = [enc(text(p)) for p in B], [wid[p['w'][p['t']]] for p in B]
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for J in packs(ids, sorted(range(BS), key=lambda j: -len(ids[j])), TB):
                l = F.cross_entropy(last(net, [ids[j] for j in J]), torch.tensor([y[j] for j in J], device=net.dev), reduction='sum') / BS
                l.backward()
                tot = tot + l.detach()
            torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
            opt.step()
            run.append(tot)
            if (st + 1) % 100 == 0 or st + 1 == steps:
                log(f's{seed} step {st + 1} loss {torch.stack(run[-100:]).mean().item():.3f} s {f.s.item():.4f} {time.time() - t0:.0f}s')
        torch.save({k: v.detach().cpu() for k, v in f.state_dict().items()}, os.path.join(OUT, 'logs', f'{a.model}_s{seed}.pt'))
        score(f's{seed}', {'loss': torch.stack(run[-100:]).mean().item(), 'train_sec': round(time.time() - t0)})
        hold['f'] = None
    log('all done')


if __name__ == '__main__':
    main()
