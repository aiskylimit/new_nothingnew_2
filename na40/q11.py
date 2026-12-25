"""GSM8K arms, 2 and 4 passes"""
import argparse, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import q6
from common import OUT, STOP_IDS, finalize, h, load_tok, model_path, out_ok, write_jsonl
from core import left_pad
from exp_a import strip_stop
from keep import KEEP
from q5 import load
from q9 import num
import re
CAP, SEEDS = 1024, (23, 24, 25)
# name: (loss depths, apply mode while training, questions, steps, [(eval mode, depth)])
ARMS = {
    'four': ((4,), 'full', 'kept', 128, [(m, d) for m in ('full', 'delta', 'first', 'scale') for d in (2, 4)] + [('late', 4)]),
    'two': ((2,), 'full', 'kept', 128, [('full', 2)]),
    'joint': ((2, 4), 'full', 'kept', 128, [('full', 2), ('full', 4)]),
    'dfour': ((4,), 'delta', 'kept', 128, [('delta', 2), ('delta', 4)]),
    'bigtwo': ((2,), 'full', 'all', 512, [('full', 2)]),
    'bigfour': ((4,), 'full', 'all', 512, [('full', 2), ('full', 4)]),
}


class Low(nn.Module):
    def __init__(self, base, st, r, gen):
        super().__init__()
        self.base, self.st, self.prev, self.c, self.sq = base, st, None, 1.0, None
        a, b = base.in_features, base.out_features
        self.A = nn.Parameter((torch.rand(r, a, generator=gen) * 2 - 1).to(base.weight.device) / a ** 0.5)
        self.B = nn.Parameter(torch.zeros(b, r, device=base.weight.device))

    def forward(self, x):
        y, st, u = self.base(x), self.st, self.st.u
        m = st.on
        if not m or (m == 'first' and u > 1) or (m == 'late' and u < 3):
            return y
        w = 2.0 * F.linear(F.linear(x.float(), self.A), self.B)
        if m == 'delta' or self.sq is not None:
            p, self.prev = (self.prev if u > 1 else None), w
            dw = w if p is None else w - p
            if self.sq is not None:
                k = st.ok
                self.sq += torch.stack([dw[k].double().pow(2).sum(), w[k].double().pow(2).sum()])
            if m == 'delta':
                w = dw
        elif m == 'scale':
            w = self.c * w
        return y + w.to(y.dtype)


q6.LoRA = Low


def mods(net):
    return [getattr(a, n) for a, _ in net.L for n in ('q_proj', 'v_proj')]


def calibrate(net, seqs):
    M = mods(net)
    for m in M:
        m.sq = torch.zeros(2, dtype=torch.double, device=net.dev)
    net.st.on = 'full'
    with torch.no_grad():
        for i in range(0, len(seqs), 8):
            ids, ok, pos = q6.pad(seqs[i:i + 8], net.dev)
            net.st.ok = ok
            net.run(ids, ok, pos)
    for m in M:
        m.c, m.sq, m.prev = float((m.sq[0] / m.sq[1].clamp(min=1e-30)).sqrt()), None, None
    return [round(m.c, 4) for m in M]


@torch.no_grad()
def gen(net, P, d, cap, gb=32.0, chunk=128, max_rows=512):
    """greedy, d passes. Cache grows in chunks, finished rows leave, rows that do not fit any more are restarted later."""
    m, dev, c = net.m, net.dev, net.m.c
    per = 2 * c['num_key_value_heads'] * c['head_dim'] * m.n_layers * d * torch.finfo(net.dtype).bits // 8
    bud = int(gb * 2 ** 30 // per)
    res, todo, est = [None] * len(P), sorted(range(len(P)), key=lambda i: -len(P[i])), 2 * chunk
    stop, keep, steps, again = torch.tensor(STOP_IDS, device=dev), m.n_loops, 0, []
    m.n_loops = d
    try:
        while todo:
            n = max(1, min(max_rows, len(todo), bud // (len(P[todo[0]]) + est)))
            idx, todo, late = todo[:n], todo[n:], []
            ids, ok, pos = (x.to(dev) for x in left_pad([P[i] for i in idx], 0))
            B, T = ids.shape
            size = T + chunk
            cache = m.new_cache(B, size, dev, net.dtype)
            row, out = torch.arange(B, device=dev), torch.zeros(B, cap, dtype=torch.long, device=dev)
            live, hs = torch.ones(B, dtype=torch.bool, device=dev), m.step(ids, pos, cache, 0, ok)[0]
            nxt, kok = pos[:, -1] + 1, ok
            for s in range(cap):
                t = m.lm_head(hs[d - 1][:, -1]).float().argmax(-1)
                t = torch.where(live, t, torch.zeros_like(t))
                out[:, s] = t
                live = live & ~torch.isin(t, stop)
                steps += 1
                last = s == cap - 1
                if last or s % 16 == 15 or T + s + 1 == size:
                    lv = live.tolist()
                    if last or not all(lv):
                        gone = [i for i, l in enumerate(lv) if not l or last]
                        O, R = out[gone, :s + 1].cpu(), row[gone].tolist()
                        isst = torch.isin(O, stop.cpu())
                        for j, (g, r) in enumerate(zip(gone, R)):
                            e = isst[j].nonzero()
                            q = int(e[0]) + 1 if len(e) else s + 1
                            res[idx[r]] = {'ids': O[j, :q].tolist(), 'finish': 'stop' if len(e) else 'length'}
                        if last or not any(lv):
                            break
                    nl = sum(lv)
                    grow = T + s + 1 == size
                    fit = max(1, bud // (size + chunk)) if grow else nl
                    ix = [i for i, l in enumerate(lv) if l]
                    if nl > fit:
                        late += [idx[r] for r in row[ix[fit:]].tolist()]
                        ix = ix[:fit]
                    if len(ix) < 0.8 * len(lv) or nl > fit:
                        x = torch.tensor(ix, device=dev)
                        for C in cache:
                            for a in range(len(C)):
                                C[a] = tuple(z[x] for z in C[a])
                        t, live, nxt, kok, row, out = t[x], live[x], nxt[x], kok[x], row[x], out[x]
                    if grow:
                        size += chunk
                        for C in cache:
                            for a in range(len(C)):
                                C[a] = tuple(F.pad(z, (0, 0, 0, chunk)) for z in C[a])
                kok = torch.cat([kok, torch.ones(len(kok), 1, dtype=torch.bool, device=dev)], 1)
                hs = m.step(t[:, None], nxt[:, None], cache, T + s, kok)[0]
                nxt = nxt + 1
            del cache
            again += late
            if not todo and again:
                todo, again, est = sorted(again, key=lambda i: -len(P[i])), [], cap
    finally:
        m.n_loops = keep
    assert all(r is not None for r in res)
    return res, steps


def train(net, tr, depths, mode, seed, steps, bs, log):
    """same optimiser, order and start as before; loss = mean over the given depths"""
    lr = getattr(mode, 'lr', 2e-4)
    par = q6.add_lora(net, seed, getattr(mode, 'r', 8))
    net.st.on = mode
    opt = torch.optim.AdamW(par, lr=lr, weight_decay=0.0)
    order, t0, tot = sorted(range(len(tr)), key=lambda i: h('tr', seed, i)), time.time(), None
    for s in range(steps):
        B = [tr[order[(s * bs + j) % len(order)]] for j in range(bs)]
        for q in opt.param_groups:
            q['lr'] = lr * min(1, (s + 1) / 10)
        opt.zero_grad(set_to_none=True)
        B.sort(key=lambda t: len(t[0]) + len(t[1]))
        ntok, tot = sum(len(a) for _, a in B), 0.0
        for c in range(0, len(B), q6.MB):
            b = B[c:c + q6.MB]
            ids, ok, pos = q6.pad([p + a for p, a in b], net.dev)
            T, w = ids.shape[1], torch.zeros_like(ok)
            for j, (p, a) in enumerate(b):
                w[j, T - len(a) - 1:T - 1] = True
            y = ids.roll(-1, 1)[w]
            hs = net.run(ids, ok, pos, loops=max(depths))
            loss = sum(F.cross_entropy(net.head(hs[d - 1][w]).float(), y, reduction='sum') for d in depths) / ntok / len(depths)
            loss.backward()
            tot = tot + loss.detach()
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        if (s + 1) % 64 == 0 or s + 1 == steps:
            log(f'  step {s + 1} loss {float(tot):.3f} {time.time() - t0:.0f}s')
    for m in mods(net):
        m.prev = None
    return round(float(tot), 4), round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)
    path = lambda n: os.path.join(OUT, 'k', a.model, n + '.jsonl')
    f, raw = load('gsm')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    gold = lambda r: r['answer'].split('####')[1].strip().replace(',', '')
    sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + gold(r)
    net = q6.Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    end = [tok.convert_tokens_to_ids('<|im_end|>')]
    pr = lambda r: q6.gsm_prompt(tok, r['question'])
    pair = lambda r: (pr(r), tok(sol(r), add_special_tokens=False)['input_ids'] + end)
    n_ev, cap, gb = (a.limit, 48, 1.0) if a.limit else (400, CAP, 32.0)
    ev = raw[6000:6000 + n_ev]
    P = [pr(r) for r in ev]
    TR = {'kept': [pair(raw[600 + i]) for i in KEEP[a.model]], 'all': [pair(r) for r in raw[600:5000]]}
    log(f"train {({k: len(v) for k, v in TR.items()})} eval {len(ev)}")

    def evl(name, modes, extra, t1):
        rows, sec = [], {}
        for mode, d in modes:
            net.st.on, t0 = mode, time.time()
            R, st = gen(net, P, d, cap, gb)
            sec[f'{mode}{d}'] = [round(time.time() - t0, 1), st]
            X = [{'i': i, 'mode': mode, 'd': d, 'gold': gold(r), 'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'n': len(x['ids']), 'finish': x['finish']} for i, (r, x) in enumerate(zip(ev, R))]
            rows += X
            log(f"{name} {mode or 'none'} {d}: acc {sum(num(x['text']) == float(x['gold']) for x in X) / len(X):.3f} tokens {sum(x['n'] for x in X) / len(X):.0f} {sec[f'{mode}{d}'][0]}s {st} steps")
        write_jsonl(path(name), rows)
        finalize(path(name), [f], vars(a), rows=len(rows), sec=sec, total=round(time.time() - t1, 1), **extra)
    if not out_ok(path('base'), [f], vars(a)):
        evl('base', [('', 2), ('', 4)], {}, time.time())
    for seed in SEEDS[:1] if a.limit else SEEDS:
        for arm, (depths, mode, data, steps, modes) in ARMS.items():
            n, t1 = f'{arm}_{seed}', time.time()
            if out_ok(path(n), [f], vars(a)):
                continue
            log(n)
            loss, ts = train(net, TR[data], depths, mode, seed, 2 if a.limit else steps, 4 if a.limit else 16, log)
            ex = {'loss': loss, 'train_sec': ts, 'questions': len(TR[data])}
            if arm == 'four':
                ex['scale'] = calibrate(net, [p + y for p, y in TR[data][:32]])
                log(f"  scale factors median {sorted(ex['scale'])[len(ex['scale']) // 2]}")
            evl(n, modes, ex, t1)
            q6.drop_lora(net)
            net.st.on = ()


if __name__ == '__main__':
    main()
