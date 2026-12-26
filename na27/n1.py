"""usage: n1.py --model <name> [--limit n]   small maps for one-pass models (trained here) or saved ones, all on one new test set"""
import argparse, json, os, random, time
import torch
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
import torch.nn.functional as F
import q6
from common import BASE, OUT, load_tok, model_path
from t21 import BS, EB, LMAX, LR, STEPS, TB, Map, last, log, make, packs, pools, solve
from t21 import text as plain
from t23 import draw, text
SITE = {'dense14': 7, 'dense26': 9, 'ouro14': 6, 'ouro26': 12}
LENS, N = (8, 16, 24, 32, 40, 48, 64, 80, 96), 300
V = (('flat', 0, 0), ('flat', 3, 0), ('tree', 0, 0), ('flat', 0, 1), ('flat', 3, 1), ('tree', 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    K, own = os.path.join(OUT, 'k', a.model), a.model.startswith('dense')
    os.makedirs(K, exist_ok=True)
    net, tok = q6.Net(a.model, 'cuda', torch.bfloat16), load_tok(model_path(a.model))
    names, words = pools(tok)
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    wid = {w: enc(' ' + w)[0] for w in words}
    lens = (4, 6) if a.limit else LENS
    assert len(words) >= 20 and len(names) > 4 * max(lens) and len(net.L) > SITE[a.model]
    g, T, n4 = random.Random(2801), [], {}
    for d in lens:
        for i in range(a.limit or N):
            p = draw(g, names, words, d)
            for kind, k, cut in V:
                s = text(p, kind, k, cut)
                assert solve(s) == (p['spare'] if cut else p['w'][p['t']])
                T.append(({'d': d, 'i': i, 'v': kind, 'k': k, 'cut': cut, 't': p['t'], 'opt': p['w']}, enc(s)))
                assert n4.setdefault((d, i), len(T[-1][1])) == len(T[-1][1])
    P = [x for _, x in T]
    order = sorted(range(len(P)), key=lambda j: -len(P[j]))
    log(f'{len(names)} names {len(words)} words {len(P)} items, tokens max {len(P[order[0]])}')
    hold, hits = {}, [0]

    def hook(m, x):
        if hold.get('f'):
            hits[0] += 1
            return (hold['f'](x[0]),) + x[1:]
    (net.m.layers if net.loop else net.m.model.layers)[SITE[a.model]].register_forward_pre_hook(hook)

    @torch.no_grad()
    def score(name, extra):
        t0, R = time.time(), [None] * len(P)
        for J in packs(P, order, EB):
            L = last(net, [P[j] for j in J]).cpu()
            top = L.argmax(-1).tolist()
            for r, j in enumerate(J):
                R[j] = {**T[j][0], 'lo': [round(L[r, wid[w]].item(), 3) for w in T[j][0]['opt']], 'top': top[r]}
        f = os.path.join(K, name + '.jsonl')
        with open(f + '.tmp', 'w') as h:
            h.write(json.dumps(extra) + '\n' + ''.join(json.dumps(r) + '\n' for r in R))
        os.replace(f + '.tmp', f)
        ok = {}
        for r in R:
            ok.setdefault((r['d'], r['v'], r['k'], r['cut']), []).append(max(range(4), key=r['lo'].__getitem__) == r['t'])
        for v in V:
            log(f'{name} {v[0]}{v[1]}{"x" if v[2] else ""} ' + ' '.join(f'{d}:{sum(ok[(d, *v)]) / len(ok[(d, *v)]):.3f}' for d in lens))
        log(f'{name} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')

    def fit(seed):
        """same recipe and program stream as t21's maps"""
        g, f, steps, lmax = random.Random(seed), Map(net.dim, seed, net.dev), *((3, 5) if a.limit else (STEPS, LMAX))
        opt, t0, run, hold['f'] = torch.optim.AdamW(f.parameters(), lr=LR, weight_decay=0.0), time.time(), [], f
        for st in range(steps):
            B = [make(g, names, words, g.randint(2, 4), g.randint(1, lmax)) for _ in range(BS)]
            ids, y = [enc(plain(p)) for p in B], [wid[p['w'][p['t']]] for p in B]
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
                log(f'{seed} step {st + 1} loss {torch.stack(run[-100:]).mean().item():.3f} s {f.s.item():.4f} {time.time() - t0:.0f}s')
        torch.save({k: v.detach().cpu() for k, v in f.state_dict().items()}, os.path.join(OUT, 'logs', f'{a.model}_s{seed}.pt'))
        return {'loss': torch.stack(run[-100:]).mean().item(), 'train_sec': round(time.time() - t0)}
    if own and not os.path.exists(os.path.join(K, 'base.jsonl')):
        score('base', {})
    for seed in ((71,) if a.limit else (71, 72, 73) if own else (71, 72)):
        if os.path.exists(os.path.join(K, f's{seed}.jsonl')):
            continue
        extra = {}
        if own:
            extra = fit(seed)
        else:
            hold['f'] = f = Map(net.dim, seed, net.dev)
            f.load_state_dict(torch.load(os.path.join(BASE, 'out', 'r21', 'logs', f'{a.model}_s{seed}.pt'), map_location=net.dev))
        hits[0] = 0
        score(f's{seed}', extra)
        assert hits[0] > 0
        hold['f'] = None
    log('all done')


if __name__ == '__main__':
    main()
