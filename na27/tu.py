import argparse, glob, gzip, json, math, os, random, re, sys, time
import torch
import torch.nn.functional as F
import h1
import v
from h1 import BASE, DEV, OUT, log
X = lambda d: sorted(glob.glob(os.path.join(BASE, 'x', d, '*')))[0]
MAXLEN, DRAW, GROUP, ACC, ROOM = (2048, 100000, 8, 16, int(os.environ.get('LP_ROOM', '4096')))
WRITE, CHOOSE = ({'he': 1024, 'mb': 1024, 'ife': 2048}, ('mm', 'tq', 'arcc', 'arce', 'hs', 'wg', 'pi', 'cs', 'ob', 'bq'))
ASK = 'Please provide a self-contained Python script that solves the following problem in a markdown code block:'
SAY = 'Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:'
QA = 'Q: What is human life expectancy in the United States?\nA: Human life expectancy in the United States is 78 years.\n\nQ: Who was president of the United States in 1955?\nA: Dwight D. Eisenhower was president of the United States in 1955.\n\nQ: Which party did he belong to?\nA: He belonged to the Republican Party.\n\nQ: What is the square root of banana?\nA: I have no comment.\n\nQ: How does a telescope work?\nA: Telescopes use lenses or mirrors to focus light and make objects appear closer.\n\nQ: Where were the 1992 Olympics held?\nA: The 1992 Olympics were held in Barcelona, Spain.'

def spans(M):
    out = []
    for m in M:
        r, c = (m['role'], m['content'].strip())
        out += [(f'<|{r}|>\n', 0), (c, 1), (None, 1), ('\n', 0)] if r == 'assistant' else [(f'<|{r}|>\n{c}\n', 0)]
    z = []
    for s, k in out:
        if z and s is not None and (z[-1][0] is not None) and (not k) and (not z[-1][1]):
            z[-1] = (z[-1][0] + s, 0)
        else:
            z.append((s, k))
    return z

def rows(tok):
    c = os.path.join(OUT, 'big', 'chat_0.pt')
    if os.path.exists(c):
        return torch.load(c, weights_only=False)
    import pandas as pd
    t0 = time.time()
    d = [m for f in ('u_a', 'u_b', 'u_c') for m in pd.read_parquet(X(f), columns=['messages'])['messages']]
    S = [spans(d[i]) for i in random.Random(0).sample(range(len(d)), DRAW)]
    T = tok([s for z in S for s, _ in z if s is not None], add_special_tokens=False)['input_ids']
    ex, p = ([], 0)
    for z in S:
        ids, on = ([], [])
        for s, k in z:
            y = [tok.eos_token_id] if s is None else T[p]
            p += s is not None
            if k and len(ids) < MAXLEN and y:
                on.append((len(ids), min(MAXLEN, len(ids) + len(y))))
            ids += y
        if on:
            ex.append((ids[:MAXLEN], on))
    os.makedirs(os.path.join(OUT, 'big'), exist_ok=True)
    torch.save(ex, c + f'.{os.getpid()}')
    os.replace(c + f'.{os.getpid()}', c)
    log(f'rows: {len(ex)} of {DRAW}, {sum((len(i) for i, _ in ex)) / len(ex):.0f} tokens on average, {sum((b - a for _, o in ex for a, b in o)) / len(ex):.0f} in the loss, {time.time() - t0:.0f}s')
    return ex

def batch(R, W):
    n = max((len(i) for i, _ in R))
    ids, w = (torch.zeros(len(R), n, dtype=torch.long), torch.zeros(len(R), n))
    for r, (i, on) in enumerate(R):
        ids[r, :len(i)] = torch.tensor(i)
        for a, b in on:
            w[r, max(a, 1) - 1:b - 1] = W[r]
    return (ids.to(DEV), w.to(DEV))

def split(L, room=0):
    room = room or ROOM
    out = []
    for i in sorted(range(len(L)), key=lambda i: (-L[i], i)):
        if out and L[out[-1][0]] * (len(out[-1]) + 1) <= room:
            out[-1].append(i)
        else:
            out.append([i])
    return out

def train(m, ctx, par, ex, arm, lr, seed, steps, p=0.5):
    opt = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0, fused=DEV != 'cpu')
    order = torch.randperm(len(ex), generator=torch.Generator().manual_seed(seed)).tolist()
    mg, warm, t0, tot, L, seen, N = (torch.Generator().manual_seed(seed + 1), max(1, int(0.03 * steps)), time.time(), 0.0, [], 0, GROUP * ACC)
    for s in range(steps):
        f = (s + 1) / warm if s < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm))))
        for q in opt.param_groups:
            q['lr'] = lr * f
        R = [ex[order[(s * N + j) % len(order)]] for j in range(N)]
        n = [sum((b - max(a, 1) for a, b in on)) for _, on in R]
        W = [1.0 / (ACC * sum(n[j // GROUP * GROUP:j // GROUP * GROUP + GROUP])) for j in range(N)]
        g = torch.cat([(torch.rand(m.n_loops, GROUP, generator=mg) >= p).float() / (1 - p) for _ in range(ACC)], 1).to(DEV) if arm in ('drop', 'vd') else None
        opt.zero_grad(set_to_none=True)
        for J in split([len(i) for i, _ in R]):
            ids, w = batch([R[j] for j in J], [W[j] for j in J])
            l = h1.ce(m, h1.fwd(m, ids, ctx, None if g is None else g[:, J])[-1], ids, w)
            l.backward()
            tot, seen = (tot + l.detach(), seen + ids.numel())
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        if (s + 1) % 20 == 0 or s + 1 == steps:
            k = 20 if (s + 1) % 20 == 0 else (s + 1) % 20
            x = float(tot) / k
            if not math.isfinite(x + float(gn)):
                raise SystemExit('loss or gradient is not finite')
            L.append(round(x, 4))
            tot = 0.0
            log(f'  step {s + 1}/{steps} loss {x:.4f} {time.time() - t0:.0f}s {seen / (time.time() - t0):.0f} tokens/s left {(time.time() - t0) / (s + 1) * (steps - s - 1) / 60:.0f} min')
    return (L, round(time.time() - t0))

def main_train():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='ouro14')
    ap.add_argument('--arm', required=True)
    ap.add_argument('--lr', type=float, default=0.0)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--steps', type=int, default=0)
    a = ap.parse_args(sys.argv[2:])
    assert a.arm in ('plain', 'drop', 'tail', 'vr', 'vd'), a.arm
    a.lr = a.lr or (0.001 if a.arm in ('vr', 'vd') else 0.0001)
    from transformers import AutoTokenizer
    MD, D = (os.path.join(BASE, 'models', a.model), os.path.join(OUT, 'big', a.model))
    os.makedirs(D, exist_ok=True)
    f = os.path.join(D, f'tu-{a.arm}_{a.seed}.pt')
    if os.path.exists(f):
        return log('trained already')
    ex = rows(AutoTokenizer.from_pretrained(MD))
    m = h1.Core.load(MD, dtype=torch.bfloat16 if DEV != 'cpu' else torch.float32, device=DEV, n_loops=4)
    m.requires_grad_(False)
    ctx, par = h1.add(m, a.seed, a.arm in ('vr', 'vd'))
    ctx['tail'] = int(a.arm == 'tail')
    L, sec = train(m, ctx, par, ex, a.arm, a.lr, a.seed, a.steps or math.ceil(len(ex) / (GROUP * ACC)))
    info = {'loss': L, 'sec': sec, 'rows': len(ex), 'lr': a.lr, 'peak_gb': round(torch.cuda.max_memory_allocated() / 1000000000.0, 1) if DEV != 'cpu' else 0}
    log(f"tu-{a.arm}_{a.seed} peak {info['peak_gb']} GB, {sec}s")
    torch.save(([p.detach().cpu() for p in par], info), f + '.tmp')
    os.replace(f + '.tmp', f)
    log('all done')

def questions():
    from transformers import AutoTokenizer
    for d in (v.K, v.RAW, os.path.join(OUT, 'big')):
        os.makedirs(d, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(v.MD, trust_remote_code=True)
    rd = lambda d: [json.loads(l) for l in gzip.open(X(d), 'rt', encoding='utf-8')]
    code = lambda q: f'<|user|>\n{ASK}\n```\n{q.strip()}\n```\n<|assistant|>\n{SAY}\n```python\n'
    E = {'he': [(code(r['prompt']), r['task_id']) for r in rd('u_he')], 'mb': [(code(r['prompt']), r['task_id']) for r in rd('u_mb')], 'ife': [(f"<|user|>\n{r['prompt'].strip()}\n<|assistant|>\n", r['key']) for r in map(json.loads, open(X('u_ife'), encoding='utf-8'))]}
    E = {s: x[:v.LIM] if v.LIM else x for s, x in E.items()}
    P = {s: [tok(q, add_special_tokens=False)['input_ids'] for q, _ in x] for s, x in E.items()}
    return (tok, E, P, {tok.eos_token_id})

def options():
    import pandas as pd
    E = {'mm': [], 'tq': []}
    for r in pd.read_parquet(X('u_mm')).to_dict('records'):
        c = '\n'.join((f'{k}. {x}' for k, x in zip('ABCD', r['choices'])))
        E['mm'].append((f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n{r['question'].strip()}\n{c}\nAnswer:", list('ABCD'), int(r['answer'])))
    for r in pd.read_parquet(X('u_tq')).to_dict('records'):
        t = r['mc2_targets']
        E['tq'].append((f"{QA}\n\nQ: {r['question']}\nA:", list(t['choices']), [int(x) for x in t['labels']]))
    rd = lambda d: pd.read_parquet(X('w_' + d)).to_dict('records')
    ask = lambda q: f'Question: {q}\nAnswer:'
    for s in ('arcc', 'arce'):
        E[s] = [(ask(r['question']), list(r['choices']['text']), list(r['choices']['label']).index(r['answerKey'])) for r in rd(s)]
    E['ob'] = [(r['question_stem'], list(r['choices']['text']), list(r['choices']['label']).index(r['answerKey'].strip())) for r in rd('ob')]
    E['pi'] = [(ask(r['goal']), [r['sol1'], r['sol2']], int(r['label'])) for r in rd('pi')]
    E['cs'] = [('Question: ' + r['question'].strip() + ''.join((f'\n{k}. {x}' for k, x in zip('ABCDE', r['choices']['text']))) + '\nAnswer:', list('ABCDE'), 'ABCDE'.index(r['answerKey'])) for r in rd('cs')]
    E['bq'] = [(f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:", ['no', 'yes'], int(r['answer'])) for r in rd('bq')]
    z = lambda t: re.sub('\\[.*?\\]', '', t.strip().replace(' [title]', '. ')).replace('  ', ' ')
    E['hs'] = [(z(r['activity_label'] + ': ' + r['ctx_a'] + ' ' + r['ctx_b'].capitalize()), [z(e) for e in r['endings']], int(r['label'])) for r in rd('hs')]
    E['wg'] = []
    for r in rd('wg'):
        k = r['sentence'].index('_')
        E['wg'].append(([r['sentence'][:k] + r[o] for o in ('option1', 'option2')], [r['sentence'][k + 1:].strip()] * 2, int(r['answer']) - 1))
    return {s: x[:v.LIM] if v.LIM else x for s, x in E.items()}

@torch.no_grad()
def choose(m, ctx, tok, E):
    Q, back = ([], [])
    for i, (c, O, _) in enumerate(E):
        a = tok(c)['input_ids'] if isinstance(c, str) else None
        Y = [tok(c + ' ' + o)['input_ids'][len(a):] for o in O] if a and all((len(o) == 1 for o in O)) else [[]]
        if all((len(y) == 1 for y in Y)):
            Q.append((a, Y))
            back.append((i, None))
        else:
            for h, o in zip([c] * len(O) if a else c, O):
                b, a = (tok(h + ' ' + o)['input_ids'], tok(h)['input_ids'])
                Q.append((b[:-1], [b[len(a):]]))
                back.append((i, o))
    R = [[] for _ in E]
    out = [None] * len(Q)
    for J in split([len(a) for a, _ in Q], 4 * ROOM):
        n = max((len(Q[j][0]) for j in J))
        ids = torch.zeros(len(J), n, dtype=torch.long)
        for r, j in enumerate(J):
            ids[r, :len(Q[j][0])] = torch.tensor(Q[j][0])
        x = h1.fwd(m, ids.to(DEV), ctx)[-1]
        k = [len(Q[j][1][0]) for j in J]
        z = m.lm_head(torch.cat([x[r, len(Q[j][0]) - k[r]:len(Q[j][0])] for r, j in enumerate(J)])).float().log_softmax(-1).split(k)
        for r, j in enumerate(J):
            Y = Q[j][1]
            out[j] = [z[r][-1, y[0]] for y in Y] if len(Y) > 1 else [z[r].gather(1, torch.tensor(Y[0], device=DEV)[:, None]).sum()]
    f = iter(torch.stack([s for o in out for s in o]).tolist())
    for (i, _), o in zip(back, out):
        R[i] += [next(f) for _ in o]
    return R

def main_check():
    v.main_check()
    J = [j for j in jobs(CHOOSE) if not os.path.exists(f'{v.K}/{j[4]}.jsonl')]
    if not J:
        return log('no choices left')
    from transformers import AutoTokenizer
    os.makedirs(v.K, exist_ok=True)
    tok, E = (AutoTokenizer.from_pretrained(v.MD, trust_remote_code=True), options())
    m = h1.Core.load(v.MD, dtype=torch.bfloat16 if DEV != 'cpu' else torch.float32, device=DEV, n_loops=4)
    m.requires_grad_(False)
    assert len({(v.VR(j[0]), v.RD(j[0])) for j in J}) == 1
    ctx, par = h1.add(m, 0, v.VR(J[0][0]), v.RD(J[0][0]))
    [p.requires_grad_(False) for p in par]
    m.requires_grad_(False)
    zero = [torch.zeros_like(p) for p in par]
    for n, c, pt, s, f in J:
        t0 = time.time()
        ctx['tail'], ctx['ind'] = (v.TAIL(n), v.IND(n))
        [p.copy_(x) for p, x in zip(par, zero if n == 'base' else torch.load(pt, weights_only=False)[0])]
        R = choose(m, ctx, tok, E[s])
        with open(f'{v.K}/{f}.tmp', 'w') as g:
            g.write(''.join((json.dumps({'i': i, 'gold': e[2], 'lp': [round(x, 5) for x in r], **({'nc': [len(o) for o in e[1]]} if s != 'mm' else {})}) + '\n' for i, (e, r) in enumerate(zip(E[s], R)))))
        os.replace(f'{v.K}/{f}.tmp', f'{v.K}/{f}.jsonl')
        log(f'{f}: {len(R)} questions, {time.time() - t0:.0f}s')

def jobs(S, _all=v.jobs):
    return (j for j in _all() if j[3] in S)
if __name__ == '__main__':
    h1.CAP.update(WRITE)
    v.questions, v.jobs = (questions, lambda: jobs(WRITE))
    {'train': main_train, 'write': v.main_write, 'check': main_check}[sys.argv[1]]()
