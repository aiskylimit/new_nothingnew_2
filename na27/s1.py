import json, os, sys, time
import torch
import h1
from h1 import DEV, KV_GB, GROW, CAP, HEAD, log
NAME, W = ('drop-25000_101', 32)

def trig(t, w):
    seen, out = ({}, [])
    for i in range(1, len(t) + 1):
        s = tuple(t[i - w:i]) if i >= w else None
        out.append(s is not None and seen.get(s, 1 << 60) <= i - w)
        if s is not None:
            seen.setdefault(s, i)
    return out

def gates(arm, n_loops, prompt, rep):
    on = torch.ones_like(prompt)
    if arm == 'skip':
        return [on] * (n_loops - 1) + [~rep]
    f = {'first': lambda u: on if u == 0 else ~on, 'last': lambda u: on if u == n_loops - 1 else ~on, 'read': lambda u: on if u == n_loops - 1 else prompt, 'prompt': lambda u: prompt}
    return [f[arm](u) if arm in f else on for u in range(n_loops)]

def step(m, ctx, ids, pos, C, start, ok, g):
    B, T = ids.shape
    x = m.embed_tokens(ids)
    cos, sin = m._cos_sin(pos, x.dtype)
    L = start + T
    mask = torch.ones(T, L, dtype=torch.bool, device=ids.device).tril(diagonal=start)[None, None] & ok[:, None, None, :L]
    eye = torch.zeros(T, L, dtype=torch.bool, device=ids.device)
    eye[torch.arange(T), start + torch.arange(T)] = True
    mask = mask | eye[None, None] & ~mask.any(-1, keepdim=True)
    for u in range(m.n_loops):
        ctx['g'] = g[u]
        for li, l in enumerate(m.layers):
            x = l(x, cos, sin, C[u][li], start, mask)
        x = m.norm(x)
    ctx['g'] = None
    return m.lm_head(x[:, -1]).float()

@torch.no_grad()
def write(m, ctx, P, cap, stop, arm, w=W, rows=None):
    c, el = (m.c, torch.finfo(m.embed_tokens.weight.dtype).bits // 8)
    slots = KV_GB * 1000000000.0 / (2 * c['num_key_value_heads'] * c['head_dim'] * m.n_layers * m.n_loops * el)
    R, st, t0, shown = ([[] for _ in P], torch.tensor(sorted(stop), device=DEV), time.time(), time.time())
    todo = list(range(len(P)))
    n = lambda i: len(P[i]) + len(R[i])
    while todo:
        todo.sort(key=lambda i: -n(i))
        k = min(len(todo), rows or max(1, int(slots / (n(todo[0]) + GROW))))
        J, todo = (todo[:k], todo[k:])
        S, T = (min(GROW, max((cap - len(R[i]) for i in J))), n(J[0]))
        ids = torch.tensor([[0] * (T - n(i)) + P[i] + R[i] for i in J], device=DEV)
        ok = torch.zeros(k, T + S, dtype=torch.bool, device=DEV)
        ok[:, T:] = True
        pr, buf = (torch.ones(k, T, dtype=torch.bool, device=DEV), torch.full((k, T + S), -1, device=DEV))
        for r, i in enumerate(J):
            ok[r, T - n(i):T] = True
            if R[i]:
                pr[r, T - len(R[i]):] = False
                buf[r, T - len(R[i]):T] = ids[r, T - len(R[i]):]
        rep = torch.tensor([[False] * (T - len(R[i])) + trig(R[i], w) for i in J], device=DEV)
        pos = (ok[:, :T].long().cumsum(1) - 1).clamp(min=0)
        C, live, out, nx = (m.new_cache(k, T + S, DEV, m.embed_tokens.weight.dtype), torch.ones(k, dtype=torch.bool, device=DEV), [], pos[:, -1] + 1)
        y = step(m, ctx, ids, pos, C, 0, ok, gates(arm, m.n_loops, pr, rep))
        no = torch.zeros(k, 1, dtype=torch.bool, device=DEV)
        for s in range(S):
            e = T + s
            if arm in ('skip', 'block') and e >= 2 * w:
                last = buf[:, e - w:e]
                hit = (buf[:, :e - w].unfold(1, w, 1) == last[:, None]).all(-1) & (last >= 0).all(-1)[:, None]
                if arm == 'block':
                    f = hit.any(-1)
                    j = hit.shape[1] - 1 - hit.flip(1).int().argmax(1) + w
                    y[f, buf[f, j[f]]] = float('-inf')
            t = torch.where(live, y.argmax(-1), -1)
            out.append(t)
            buf[:, e] = t
            live = live & ~torch.isin(t, st)
            if s == S - 1 or (s % 16 == 15 and (not bool(live.any()))):
                break
            r1 = no
            if arm == 'skip' and e + 1 >= 2 * w:
                last = buf[:, e + 1 - w:e + 1]
                r1 = ((buf[:, :e + 1 - w].unfold(1, w, 1) == last[:, None]).all(-1).any(-1) & (last >= 0).all(-1))[:, None]
            y = step(m, ctx, t.clamp(min=0)[:, None], nx[:, None], C, e, ok, gates(arm, m.n_loops, no, r1))
            nx = nx + 1
        del C
        for i, o, l in zip(J, torch.stack(out, 1).tolist(), live.tolist()):
            R[i] = (R[i] + [v for v in o if v >= 0])[:cap]
            if l and len(R[i]) < cap:
                todo.append(i)
        if time.time() - shown > 120:
            shown = time.time()
            log(f'  {arm}: {len(P) - len(todo)}/{len(P)} finished, {sum(map(len, R))} tokens, last round {k} rows, {shown - t0:.0f}s')
    return R

@torch.no_grad()
def off(m, ctx, P, R, arm, k=48):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    n = bad = 0
    with sdpa_kernel(SDPBackend.MATH):
        for i in sorted(range(len(P)), key=lambda i: h1.h('c', i))[:k]:
            y = R[i][:1200]
            f = torch.tensor([[False] * len(P[i]) + trig(y, W)], device=DEV)
            g = gates(arm, m.n_loops, torch.tensor([[True] * len(P[i]) + [False] * len(y)], device=DEV), f)
            L = m.lm_head(h1.fwd(m, torch.tensor([P[i] + y], device=DEV), ctx, g)[-1][0, len(P[i]) - 1:-1]).float()
            d = L.max(-1).values - L.gather(1, torch.tensor(y, device=DEV)[:, None])[:, 0] > 0.5
            if arm == 'block':
                d = d & ~f[0, len(P[i]) - 1:-1]
            n, bad = (n + len(y), bad + int(d.sum()))
    return (bad, n)

def main():
    kind, arms = (sys.argv[1], sys.argv[2].split(','))
    from transformers import AutoTokenizer
    SRC, MD, K = (os.environ['LP_SRC'], os.path.join(h1.BASE, 'models/ouro14'), os.path.join(h1.OUT, 'k'))
    os.makedirs(K, exist_ok=True)
    os.makedirs(os.path.join(h1.OUT, 'big'), exist_ok=True)
    c = os.path.join(h1.OUT, 'big', 'train_0.pt')
    if not os.path.exists(c):
        os.symlink(os.path.join(SRC, 'big', 'train_0.pt'), c)
    tok = AutoTokenizer.from_pretrained(MD)
    _, E = h1.data(tok, 0)
    m = h1.Core.load(MD, dtype=torch.bfloat16 if DEV != 'cpu' else torch.float32, device=DEV, n_loops=4)
    m.requires_grad_(False)
    ctx, par = h1.add(m, 101)
    with torch.no_grad():
        [p.copy_(s) for p, s in zip(par, torch.load(os.path.join(SRC, 'big/ouro14', NAME + '.pt'), weights_only=False)[0])]
    m.requires_grad_(False)
    stop = {tok.eos_token_id} | {i for t, i in tok.get_vocab().items() if any((s in tok.decode([i]) for s in h1.STOPS))}
    old = [json.loads(l)['text'] for l in open(os.path.join(SRC, 'k/ouro14', NAME + '_mdev_4.jsonl'))]
    sets = {'mdev': [i for i, t in enumerate(old) if any(trig(tok(t, add_special_tokens=False)['input_ids'], W))]} if kind == 'rep' else {'mdev': range(400), 'dev': range(250)}
    for arm in arms:
        for s, I in sets.items():
            f = os.path.join(K, f'{kind}-{arm}_{s}.jsonl')
            if os.path.exists(f):
                continue
            t0, I = (time.time(), list(I))
            P = [tok(HEAD.format(q=E[s][i][0]) + " Let's think step by step.", add_special_tokens=False)['input_ids'] for i in I]
            R = write(m, ctx, P, CAP[s], stop, arm)
            b, n = off(m, ctx, P, R, arm)
            log(f'{kind} {arm} {s}: {len(I)} questions, tokens {sum(map(len, R)) / len(R):.0f}, off the one-pass choice {b}/{n}, {time.time() - t0:.0f}s')
            if b > 0.003 * n:
                raise SystemExit('written tokens are not the top choice')
            with open(f + '.tmp', 'w') as g:
                g.write(''.join((json.dumps({'i': i, 'gold': E[s][i][1], 'text': tok.decode([t for t in r if t != tok.eos_token_id], skip_special_tokens=True), 'n': len(r), 'end': bool(r) and r[-1] in stop, 'off': [b, n]}, ensure_ascii=False) + '\n' for i, r in zip(I, R))))
            os.replace(f + '.tmp', f)
    log('all done')
if __name__ == '__main__':
    main()
