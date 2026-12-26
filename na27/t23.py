"""usage: t23.py --model <name> [--limit n]   more test variants for the saved maps, then other training mixes"""
import argparse, json, os, random, time
import torch
import torch.nn.functional as F
import q6
import t21
from common import BASE, OUT, load_tok, model_path
from t21 import BS, EB, HEAD, LMAX, LR, SEEDS, SITE, STEPS, TB, Map, last, log, make, packs, pools, solve
N, LENS, ARMS = 300, (48, 64, 96), ('four', 'twins', 'long')
V = [(kind, k, cut) for cut in (0, 1) for kind, k in (('flat', 0), ('flat', 1), ('flat', 2), ('flat', 3), ('tree', 0))]
FEW = [('flat', 0, 0), ('flat', 3, 0), ('flat', 0, 1), ('flat', 3, 1)]


def draw(g, names, words, d):
    """one program with everything needed for all variants: spare name, broken level, random earlier levels"""
    p = make(g, names, words, 4, d)
    used = {x for v in p['v'] for x in v}
    p['spare'] = g.choice([x for x in names if x not in used])
    p['at'] = g.randrange(1, d)
    p['up'] = [[0] + [g.randrange(l) for l in range(1, d)] for _ in range(4)]
    return p


def text(p, kind, keep, cut=0):
    """flat: the unlinked groups point to their first line; tree: to a random earlier line of their own group; cut: one line of the asked group points to a name that has no value"""
    v, t, s = p['v'], p['t'], []
    off = set([i for i in p['rank'] if i != t][keep:])
    for l, o in enumerate(p['ord']):
        for i in o:
            if l == 0:
                r = p['w'][i]
            elif i == t:
                r = p['spare'] if cut and l == p['at'] else v[i][l - 1]
            else:
                r = v[i][l - 1 if i not in off else 0 if kind == 'flat' else p['up'][i][l]]
            s.append(f'{v[i][l]} = {r}')
    return HEAD + '\n'.join(s) + f'\nprint({v[t][-1]})\nOutput:'


def tests(names, words, n, lens):
    g, T = random.Random(2301), []
    for d in lens:
        for i in range(n):
            p = draw(g, names, words, d)
            for kind, k, cut in V:
                s = text(p, kind, k, cut)
                assert solve(s) == (p['spare'] if cut else p['w'][p['t']])
                rest = [j for j in p['rank'] if j != p['t']]
                T.append(({'d': d, 'i': i, 'v': kind, 'k': k, 'cut': cut, 't': p['t'], 'linked': rest[:k], 'opt': p['w']}, s))
    return T


def batch(g, names, words, arm, lmax):
    """BS (program text, answer) pairs"""
    if arm == 'twins':
        P = [make(g, names, words, 4, g.randint(1, lmax)) for _ in range(BS // 2)]
        return [(t21.text(p, k), p['w'][p['t']]) for p in P for k in (0, 3)]
    P = [make(g, names, words, 4 if arm == 'four' else g.randint(2, 4), g.randint(1, lmax)) for _ in range(BS)]
    return [(t21.text(p), p['w'][p['t']]) for p in P]


def share(R, d, k, cut):
    x = [max(range(4), key=r['lo'].__getitem__) == r['t'] for r in R if (r['d'], r['v'], r['k'], r['cut']) == (d, 'flat', k, cut)]
    return sum(x) / len(x)


def gap(R, lens):
    """k0 minus k3 after removing answers that need no tracing"""
    f = lambda d, k: (share(R, d, k, 0) - (c := min(share(R, d, k, 1), 0.99))) / (1 - c)
    return sum(f(d, 0) - f(d, 3) for d in lens) / len(lens)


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
    lens = (6, 8) if a.limit else LENS
    T = tests(names, words, a.limit or N, lens)
    P, n4 = [enc(s) for _, s in T], {}
    for (m, _), ids in zip(T, P):
        assert n4.setdefault((m['d'], m['i']), len(ids)) == len(ids)
    log(f'test items {len(P)}, tokens max {max(map(len, P))}')
    hold = {}
    net.m.layers[SITE[a.model]].register_forward_pre_hook(lambda m, x: (hold['f'](x[0]),) + x[1:] if hold.get('f') else None)
    F_ = lambda n: os.path.join(K, n + '.jsonl')

    @torch.no_grad()
    def score(name, extra, few):
        t0, R = time.time(), {}
        J0 = [j for j in range(len(P)) if not few or (T[j][0]['v'], T[j][0]['k'], T[j][0]['cut']) in FEW]
        for J in packs(P, sorted(J0, key=lambda j: -len(P[j])), EB):
            L = last(net, [P[j] for j in J]).cpu()
            top = L.argmax(-1).tolist()
            for r, j in enumerate(J):
                o = T[j][0]['opt']
                R[j] = {**T[j][0], 'lo': [round(L[r, wid[w]].item(), 3) for w in o], 'top': top[r]}
        R = [R[j] for j in J0]
        with open(F_(name) + '.tmp', 'w') as h:
            h.write(json.dumps(extra) + '\n' + ''.join(json.dumps(r) + '\n' for r in R))
        os.replace(F_(name) + '.tmp', F_(name))
        log(name + ' ' + ' '.join(f'{d}: ' + ' '.join(f'k{k}{"x" if c else ""} {share(R, d, k, c):.3f}' for c in (0, 1) for k in ((0, 3) if few else (0, 1, 2, 3))) for d in lens) + f' {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')

    def fit(arm, seed):
        steps, lmax = (3, 5) if a.limit else (STEPS, 64 if arm == 'long' else LMAX)
        g, f = random.Random(seed), Map(net.dim, seed, net.dev)
        opt, t0, run, hold['f'] = torch.optim.AdamW(f.parameters(), lr=LR, weight_decay=0.0), time.time(), [], f
        for st in range(steps):
            B = batch(g, names, words, arm, lmax)
            ids, y = [enc(s) for s, _ in B], [wid[w] for _, w in B]
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for J in packs(ids, sorted(range(BS), key=lambda j: -len(ids[j])), TB):
                l = F.cross_entropy(last(net, [ids[j] for j in J]), torch.tensor([y[j] for j in J], device=net.dev), reduction='sum') / BS
                l.backward()
                tot = tot + l.detach()
            torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
            opt.step()
            run.append(tot)
            if (st + 1) % 200 == 0 or st + 1 == steps:
                log(f'{arm}_{seed} step {st + 1} loss {torch.stack(run[-100:]).mean().item():.3f} s {f.s.item():.4f} {time.time() - t0:.0f}s')
        torch.save({k: v.detach().cpu() for k, v in f.state_dict().items()}, os.path.join(OUT, 'logs', f'{a.model}_{arm}_{seed}.pt'))
        return {'loss': torch.stack(run[-100:]).mean().item(), 'train_sec': round(time.time() - t0)}
    G = []
    for seed in SEEDS:
        if not os.path.exists(F_(f'ref_{seed}')):
            f, q = Map(net.dim, seed, net.dev), os.path.join(BASE, 'out', 'r21', 'logs', f'{a.model}_s{seed}.pt')
            f.load_state_dict(torch.load(q, map_location=net.dev))
            hold['f'] = f
            score(f'ref_{seed}', {}, False)
        G.append(gap([json.loads(l) for l in list(open(F_(f'ref_{seed}')))[1:]], lens[:2]))
    log('gap ' + ' '.join(f'{x:+.3f}' for x in G))
    if sum(G) / len(G) < 0.1 and not a.limit:
        return log('below 0.1: no training; all done')
    for seed in SEEDS[:1] if a.limit else SEEDS:
        for arm in ARMS:
            if not os.path.exists(F_(f'{arm}_{seed}')):
                score(f'{arm}_{seed}', fit(arm, seed), True)
    log('all done')


if __name__ == '__main__':
    main()
