"""tune at a chosen number of loops, evaluate at 1, 2 and 4. usage: d1.py [--seed s] [--limit n]"""
import argparse, glob, hashlib, json, os, re, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
BASE, OUT = os.environ['LP_BASE'], os.environ['LP_OUT']
MODEL = os.environ.get('LP_MODEL', os.path.join(BASE, 'models', 'd4'))
DEV, SEEDS, STEPS, BS, LR, CAP, LOOPS = os.environ.get('LP_DEV', 'cuda'), (41, 42, 43), 128, 16, 2e-4, 1024, (1, 2, 4)
GB, MB = int(os.environ.get('LP_GB', '128')), int(os.environ.get('LP_MB', '8'))
ARMS = {'t4': (4, 'ref'), 't2': (2, 'ref'), 't1': (1, 'ref'), 'own4': (4, 'own')}
log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)


def h(*k):
    return hashlib.sha256('|'.join(map(str, k)).encode()).hexdigest()


def num(t):
    t = t.replace('\\!', '')
    b = re.findall(r'\\boxed\{([^{}]*)\}', t)
    src, k = (t.split('Answer:')[-1], 0) if 'Answer:' in t else (b[-1], 0) if b else (t, -1)
    x = re.findall(r'-?\d[\d,]*\.?\d*', src)
    v = x[k].replace(',', '').rstrip('.') if x else None
    return float(v) if v else None


class Lora(nn.Module):
    def __init__(self, base, r, g):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, generator=g).to(base.weight.device) / r)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (2.0 * F.linear(F.linear(x.float(), self.A), self.B)).to(x.dtype)


def add(m, seed, r=8):
    g, par = torch.Generator().manual_seed(seed), []
    for l in m.model.layers:
        a = getattr(l, 'self_attn', None)
        if a is None:
            continue
        for n in ('q_proj', 'v_proj'):
            w = Lora(getattr(a, n), r, g)
            setattr(a, n, w)
            par += [w.A, w.B]
    assert par
    return par


def drop(m):
    for l in m.model.layers:
        a = getattr(l, 'self_attn', None)
        for n in ('q_proj', 'v_proj') if a is not None else ():
            setattr(a, n, getattr(a, n).base)


def prompt(tok, q):
    s = tok.apply_chat_template([{'role': 'user', 'content': q + '\nSolve step by step. End with "Answer: " and the number.'}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert s.endswith('<think></think>'), s[-60:]
    return tok(s, add_special_tokens=False)['input_ids']


def loss_of(m, b, n):
    """sum over the batch of the mean target cross-entropy per example, right padding"""
    T = max(len(p) + len(a) for p, a in b)
    ids, ok = torch.zeros(len(b), T, dtype=torch.long), torch.zeros(len(b), T, dtype=torch.long)
    w = torch.zeros(len(b), T, dtype=torch.bool)
    for j, (p, a) in enumerate(b):
        ids[j, :len(p) + len(a)], ok[j, :len(p) + len(a)] = torch.tensor(p + a), 1
        w[j, len(p) - 1:len(p) + len(a) - 1] = True
    wt = torch.cat([torch.full((len(a),), 1.0 / len(a)) for _, a in b]).to(DEV)
    ids, ok, w = ids.to(DEV), ok.to(DEV), w.to(DEV)
    m.config.n_recurrent_loops = n
    x = m.model(input_ids=ids, attention_mask=ok, use_cache=False).last_hidden_state[w]
    return (F.cross_entropy(m.lm_head(x).float(), ids.roll(-1, 1)[w], reduction='none') * wt).sum()


def train(m, tr, n, seed, steps, bs):
    par = add(m, seed)
    opt, t0 = torch.optim.AdamW(par, lr=LR, weight_decay=0.0), time.time()
    order = sorted(range(len(tr)), key=lambda i: h('tr', seed, i))
    first = None
    for s in range(steps):
        B = sorted((tr[order[(s * bs + j) % len(order)]] for j in range(bs)), key=lambda t: len(t[0]) + len(t[1]))
        for q in opt.param_groups:
            q['lr'] = LR * min(1, (s + 1) / 10)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for c in range(0, bs, MB):
            l = loss_of(m, B[c:c + MB], n) / bs
            l.backward()
            tot = tot + l.detach()
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        first = float(tot) if s == 0 else first
        if (s + 1) % 64 == 0 or s + 1 == steps:
            log(f'  step {s + 1} loss {float(tot):.3f} (first {first:.3f}) {time.time() - t0:.0f}s')
    return round(first, 4), round(float(tot), 4), round(time.time() - t0, 1)


@torch.no_grad()
def gen(m, tok, P, n, cap, C=None):
    m.config.n_recurrent_loops = n
    R, idx = [None] * len(P), sorted(range(len(P)), key=lambda i: len(P[i]))
    stop = [tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id]
    for c in range(0, len(idx), GB):
        J = idx[c:c + GB]
        T = max(len(P[i]) for i in J)
        ids = torch.tensor([[stop[0]] * (T - len(P[i])) + P[i] for i in J], device=DEV)
        ok = torch.tensor([[0] * (T - len(P[i])) + [1] * len(P[i]) for i in J], device=DEV)
        o = m.generate(input_ids=ids, attention_mask=ok, max_new_tokens=cap, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, eos_token_id=stop, pad_token_id=stop[0])[:, T:].tolist()
        for i, r in zip(J, o):
            e = next((k for k, t in enumerate(r) if t in stop), None)
            if C is not None:
                C.append((P[i], r[:e + 1] if e is not None else r))
            R[i] = (tok.decode(r[:e] if e is not None else r, skip_special_tokens=True), len(r) if e is None else e + 1, 'cap' if e is None else 'stop')
    return R


@torch.no_grad()
def off(m, C, d, k=64):
    """written tokens that are more than 0.5 below the top choice of one plain pass (math kernel), and tokens looked at"""
    m.config.n_recurrent_loops = d
    C, n, bad = sorted(C, key=lambda t: h('c', *t[0][-40:]))[:k], 0, 0
    with sdpa_kernel(SDPBackend.MATH):
        for p, y in C:
            L = m(input_ids=torch.tensor([p + y], device=DEV), use_cache=False).logits[0, len(p) - 1:-1].float()
            n, bad = n + len(y), bad + int((L.max(-1).values - L.gather(1, torch.tensor(y, device=DEV)[:, None])[:, 0] > .5).sum())
    return bad, n


def gate(m, C, d, name):
    b, n = off(m, C, d)
    log(f'{name} {d}: tokens off the one-pass choice {b}/{n}')
    if b > 0.002 * n:
        raise SystemExit(f'{name}: written tokens are not the top choice')
    return b, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0, help='0: untuned and own answers only')
    a = ap.parse_args()
    import pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    f = glob.glob(os.path.join(BASE, 'x', 's_gsm', '*.parquet'))
    assert len(f) == 1, f
    raw = pd.read_parquet(f[0]).to_dict('records')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    gold = lambda r: r['answer'].split('####')[1].strip().replace(',', '')
    sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + gold(r)
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    m.requires_grad_(False)
    log(f'model generation settings, not used: {m.generation_config.to_diff_dict()}')
    m.generation_config = type(m.generation_config)()
    end = [tok.convert_tokens_to_ids('<|im_end|>')]
    n_tr, n_ev, cap, steps, bs, mino = (6, a.limit, 24, 2, 4, 0) if a.limit else (1300, 800, CAP, STEPS, BS, 500)
    TQ, ev = raw[600:600 + n_tr], raw[6000:6000 + n_ev]
    P = [prompt(tok, r['question']) for r in ev]
    enc = lambda r, s: (prompt(tok, r['question']), tok(s, add_special_tokens=False)['input_ids'] + end)
    os.makedirs(os.path.join(OUT, 'k'), exist_ok=True)
    path = lambda n: os.path.join(OUT, 'k', n + '.jsonl')

    def save(p, rows):
        with open(p + '.tmp', 'w') as g:
            g.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        os.replace(p + '.tmp', p)

    def evl(name, extra):
        rows = []
        for d in LOOPS:
            t0 = time.time()
            C = []
            R = gen(m, tok, P, d, cap, C)
            extra = {**extra, f'off{d}': gate(m, C, d, name)}
            X = [{'i': i, 'd': d, 'gold': gold(r), 'text': t, 'n': n, 'finish': e, **(extra if i == 0 else {})} for i, (r, (t, n, e)) in enumerate(zip(ev, R))]
            rows += X
            log(f"{name} {d}: tokens {sum(x['n'] for x in X) / len(X):.0f} cap {sum(x['finish'] == 'cap' for x in X)} {time.time() - t0:.0f}s")
        save(path(name), rows)
    if not os.path.exists(path('base')):
        evl('base', {})
        b = [json.loads(l) for l in open(path('base'))]
        ok = {d: sum(num(x['text']) == float(x['gold']) for x in b if x['d'] == d) / len(P) for d in LOOPS}
        log(f'untuned {ok}')
        assert a.limit or min(ok[2], ok[4]) >= 0.5, 'untuned model too weak: wrong prompt or load?'
    if not os.path.exists(path('own')):
        t0 = time.time()
        C = []
        R = gen(m, tok, [prompt(tok, r['question']) for r in TQ], 4, cap, C)
        gate(m, C, 4, 'own')
        save(path('own'), [{'i': i, 'gold': gold(r), 'text': t, 'n': n, 'finish': e, 'ok': e == 'stop' and num(t) == float(gold(r))} for i, (r, (t, n, e)) in enumerate(zip(TQ, R))])
        log(f'own answers {time.time() - t0:.0f}s')
    own = [r for r in map(json.loads, open(path('own'))) if r['ok'] or a.limit]
    TR = {'ref': [enc(r, sol(r)) for r in TQ], 'own': [enc(TQ[r['i']], r['text'].strip()) for r in own]}
    log(f"train {({k: (len(v), round(sum(len(y) for _, y in v) / max(1, len(v)))) for k, v in TR.items()})} (examples, mean target tokens)")
    for seed in (a.seed,) if a.seed else ():
        for arm, (n, data) in ARMS.items():
            name = f'{arm}_{seed}'
            if os.path.exists(path(name)):
                continue
            if len(TR[data]) < max(1, mino):
                log(f'{name}: only {len(TR[data])} examples, skipped')
                continue
            log(name)
            l0, l1, ts = train(m, TR[data], n, seed, steps, bs)
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items() if k.endswith(('.A', '.B'))}, os.path.join(OUT, 'k', name + '.pt'))
            evl(name, {'loss': [l0, l1], 'train_sec': ts, 'examples': len(TR[data])})
            drop(m)
            torch.cuda.empty_cache()
    log(f'all done, seed {a.seed}')


if __name__ == '__main__':
    main()
