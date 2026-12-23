import argparse, glob, json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import BASE, OUT, STOP_IDS, chat_ids, finalize, h, load_tok, model_path, out_ok, write_jsonl
from core import Core, left_pad
from exp_a import strip_stop
from q5 import LET, SETS, fmt, load
from q3x import load_mc
PASS = {'all': (1, 2, 3, 4), 'late': (3, 4), 'last': (4,), 'first': (1,)}
U_ARMS = [('obqa', a, s) for s in (23, 24, 25) for a in ('shared', 'late')] + [('obqa', a, 23) for a in ('joint', 'kl')] + [('gsm', a, 23) for a in ('shared', 'late', 'joint', 'kl')]
MB = int(os.environ.get('LP_MB', '4'))
CKPT_U, CKPT_V = (64, 128, 256), (3, 5, 10, 20, 40)


class St:
    u, on = 1, ()


class Net:
    """same interface for looped (4 passes, one output each) and dense models (1 pass)"""

    def __init__(self, name, device, dtype):
        self.dev, self.st, self.loop = device, St(), name.startswith('ouro')
        if self.loop:
            self.m = Core.load(model_path(name), dtype=dtype, device=device)
            self.L = [(l, l) for l in self.m.layers]
            self.m.embed_tokens.register_forward_hook(lambda *a: setattr(self.st, 'u', 1))
            self.m.norm.register_forward_hook(lambda *a: setattr(self.st, 'u', self.st.u + 1))
            self.D, self.dim = self.m.n_loops, self.m.c['hidden_size']
        else:
            import transformers
            kw = {'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype': dtype}
            self.m = transformers.AutoModelForCausalLM.from_pretrained(model_path(name), **kw).to(device).eval()
            self.L = [(l.self_attn, l.mlp) for l in self.m.model.layers]
            self.D, self.dim = 1, self.m.config.hidden_size
        self.dtype = dtype
        c = self.m.c if self.loop else self.m.config.to_dict()
        hd = c.get('head_dim') or c['hidden_size'] // c['num_attention_heads']
        per = 2 * c['num_key_value_heads'] * hd * c['num_hidden_layers'] * self.D * torch.finfo(dtype).bits // 8
        self.tokens = 6000 if device == 'cpu' else int(min(28 * 2 ** 30, 0.4 * torch.cuda.mem_get_info()[0]) / (per + 8 * self.dim))
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.head = self.m.lm_head

    def run(self, ids, ok, pos, loops=None):
        if not self.loop:
            return [self.m.model(input_ids=ids, attention_mask=ok.long(), position_ids=pos, use_cache=False).last_hidden_state]
        m, keep = self.m, self.m.n_loops
        m.n_loops = loops or keep
        try:
            return Core.step.__wrapped__(m, ids, pos, m.new_cache(*ids.shape, self.dev, self.dtype), 0, ok)[0]
        finally:
            m.n_loops = keep


class LoRA(nn.Module):

    def __init__(self, base, st, r, gen):
        super().__init__()
        self.base, self.st = base, st
        a, b = base.in_features, base.out_features
        self.A = nn.Parameter((torch.rand(r, a, generator=gen) * 2 - 1).to(base.weight.device) / a ** 0.5)
        self.B = nn.Parameter(torch.zeros(b, r, device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        if self.st.u in self.st.on:
            y = y + (2.0 * F.linear(F.linear(x.float(), self.A), self.B)).to(y.dtype)
        return y


def add_lora(net, seed, r=8):
    g, out = torch.Generator().manual_seed(seed), []
    for att, _ in net.L:
        for n in ('q_proj', 'v_proj'):
            o = getattr(att, n)
            w = LoRA(o.base if isinstance(o, LoRA) else o, net.st, r, g)
            setattr(att, n, w)
            out += [w.A, w.B]
    return out


def drop_lora(net):
    for att, _ in net.L:
        for n in ('q_proj', 'v_proj'):
            if isinstance(getattr(att, n), LoRA):
                setattr(att, n, getattr(att, n).base)


def pad(seqs, dev):
    return tuple(x.to(dev) for x in left_pad(seqs, 0))


@torch.no_grad()
def letters(net, P, ids, k):
    tokens = net.tokens
    order, res, i = sorted(range(len(P)), key=lambda j: -len(P[j])), [None] * len(P), 0
    while i < len(order):
        ix = order[i:i + max(1, min(512, tokens // len(P[order[i]])))]
        i += len(ix)
        hs = net.run(*pad([P[j] for j in ix], net.dev))
        L = torch.stack([torch.log_softmax(net.head(x[:, -1]).float(), -1)[:, ids] for x in hs], -1).cpu()
        for a, j in enumerate(ix):
            res[j] = L[a, :k[j]].tolist()
    return res


def mc_prompt(tok, q, o):
    return chat_ids(tok, q + '\n' + '\n'.join(f'{c}. {y}' for c, y in zip(LET, o)) + '\nAnswer with the letter only.')


def gsm_prompt(tok, q):
    return chat_ids(tok, q + '\nSolve step by step. End with "Answer: " and the number.')


def data(tok, lim):
    import re
    D, G = {}, {}
    for s in list(SETS) + ['arc', 'obqa']:
        if s in SETS:
            rows = [fmt(s, r)[:3] for _, r in sorted(enumerate(load(s)[1]), key=lambda t: h('s4', s, t[0]))]
        else:
            rows = [(r['q'], r['opt'], r['gold']) for r in load_mc(s)[0]]
        G[s] = rows
        D[s] = [(mc_prompt(tok, q, o), len(o), g) for q, o, g in rows[:lim or 600]]
    tr = {'obqa': [(mc_prompt(tok, q, o), LET[g]) for q, o, g in G['obqa'][600:]]}
    gs = [r for _, r in sorted(enumerate(load('gsm')[1]), key=lambda t: h('s4', 'gsm', t[0]))]
    sol = lambda a: re.sub(r'<<.*?>>', '', a.split('####')[0]).strip() + '\nAnswer: ' + a.split('####')[1].strip().replace(',', '')
    tr['gsm'] = [(gsm_prompt(tok, r['question']), sol(r['answer'])) for r in gs[600:]]
    ev = [(gsm_prompt(tok, r['question']), r['answer'].split('####')[1].strip().replace(',', '')) for r in gs[:lim or 300]]
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids'] + [tok.convert_tokens_to_ids('<|im_end|>')]
    return D, {k: [(p, enc(a)) for p, a in v] for k, v in tr.items()}, ev


def evaluate(net, D, ids):
    P, k, key = [], [], []
    for s, L in D.items():
        for i, (p, n, g) in enumerate(L):
            P.append(p); k.append(n); key.append((s, i, g))
    r = letters(net, P, ids, k)
    return [{'set': s, 'i': i, 'gold': g, 'lp': [[round(v, 4) for v in y] for y in x]} for (s, i, g), x in zip(key, r)]


def gen_gsm(net, tok, ev, lim):
    from engine import Engine
    from pick import Greedy
    e = Engine.__new__(Engine)
    c = net.m.c
    e.m, e.dev, e.dtype, e.log = net.m, net.dev, net.dtype, print
    per = 2 * c['num_key_value_heads'] * c['head_dim'] * net.m.n_layers * net.m.n_loops * torch.finfo(net.dtype).bits // 8
    e.kv_token_budget = 4096 if net.dev == 'cpu' else int(0.4 * 80 * 2 ** 30 / per)
    out = []
    for d in (2, 4):
        for (p, g), x in zip(ev, e.generate([p for p, _ in ev], 16 if lim else 400, Greedy(d), loops_needed=(d,), stop_ids=STOP_IDS, n_loops=d)):
            out.append({'set': 'gsmgen', 'd': d, 'gold': g, 'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'finish': x['finish']})
    return out


def train(net, tr, arm, seed, steps, bs, cb, log):
    net.st.on = PASS['late'] if arm == 'late' else PASS['all']
    par = add_lora(net, seed)
    opt = torch.optim.AdamW(par, lr=2e-4, weight_decay=0.0)
    order = sorted(range(len(tr)), key=lambda i: h('tr', seed, i))
    t0 = time.time()
    for s in range(steps):
        B = [tr[order[(s * bs + j) % len(order)]] for j in range(bs)]
        for q in opt.param_groups:
            q['lr'] = 2e-4 * min(1, (s + 1) / 10)
        opt.zero_grad(set_to_none=True)
        B.sort(key=lambda t: len(t[0]) + len(t[1]))
        tot, ntok = 0.0, (sum(len(a) for _, a in B), sum(len(p) + len(a) for p, a in B))
        for c in range(0, len(B), MB):
            b = B[c:c + MB]
            ids, ok, pos = pad([p + a for p, a in b], net.dev)
            T, w = ids.shape[1], torch.zeros_like(ok)
            for j, (p, a) in enumerate(b):
                w[j, T - len(a) - 1:T - 1] = True
            y = ids.roll(-1, 1)[w]
            hs = net.run(ids, ok, pos)
            ce = lambda x: F.cross_entropy(net.head(x[w]).float(), y, reduction='sum') / ntok[0]
            loss = ce(hs[-1])
            if arm == 'joint':
                loss = 0.5 * (loss + ce(hs[1]))
            if arm == 'kl':
                on, net.st.on = net.st.on, ()
                with torch.no_grad():
                    t = torch.log_softmax(net.head(net.run(ids, ok, pos, loops=2)[1][ok]).float(), -1)
                net.st.on = on
                loss = loss + F.kl_div(torch.log_softmax(net.head(hs[1][ok]).float(), -1), t, log_target=True, reduction='sum') / ntok[1]
            loss.backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        if s + 1 in CKPT_U or s + 1 == steps:
            log(f'  step {s + 1} loss {tot:.3f} {time.time() - t0:.0f}s')
            cb(s + 1)


def job_u(net, tok, a, log, path, inp):
    D, TR, ev = data(tok, a.limit)
    ids = [tok(c, add_special_tokens=False)['input_ids'][0] for c in LET]
    if not out_ok(path('base'), inp, vars(a)):
        rows = evaluate(net, D, ids) + (gen_gsm(net, tok, ev, a.limit) if net.loop else [])
        write_jsonl(path('base'), rows); finalize(path('base'), inp, vars(a), rows=len(rows))
        log('base done')
    arms = U_ARMS if net.loop else [('obqa', 'shared', s) for s in (23, 24, 25)] + [('gsm', 'shared', 23)]
    for task, arm, seed in arms:
        n = f'{task}_{arm}_{seed}'
        if out_ok(path(n), inp, vars(a)):
            continue
        t0, rows = time.time(), []
        log(n)

        def cb(s):
            last = s == (4 if a.limit else CKPT_U[-1])
            with torch.no_grad():
                R = evaluate(net, D, ids) + (gen_gsm(net, tok, ev, a.limit) if net.loop and task == 'gsm' and last else [])
            rows.extend({'step': s, **r} for r in R)
        train(net, TR[task], arm, seed, 4 if a.limit else CKPT_U[-1], 4 if a.limit else 16, cb, log)
        drop_lora(net)
        net.st.on = ()
        write_jsonl(path(n), rows); finalize(path(n), inp, vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
        log(f'{n}: rows={len(rows)} {time.time() - t0:.0f}s')


class Edits:
    """one rank-one change of down_proj per edit; row r of the batch uses edit own[r]"""

    def __init__(self, net, layer, n, d_in, d_out, seed):
        g = torch.Generator().manual_seed(seed)
        self.net, self.own = net, None
        self.v = nn.Parameter(torch.randn(n, d_in, generator=g).to(net.dev) / d_in ** 0.5)
        self.u = nn.Parameter(torch.zeros(n, d_out, device=net.dev))
        self.h = net.L[layer][1].down_proj.register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        if self.own is None or self.net.st.u not in self.net.st.on:
            return out
        s = torch.einsum('btd,bd->bt', inp[0].float(), self.v[self.own])
        return out + (s[..., None] * self.u[self.own][:, None]).to(out.dtype)


def seq_lp(net, E, items, own, grad=False):
    """summed log-probability of the target tokens at every depth"""
    tokens = net.tokens
    res, order, i = [None] * len(items), sorted(range(len(items)), key=lambda j: -len(items[j][0]) - len(items[j][1])), 0
    if grad:
        order = list(range(len(items)))
    while i < len(order):
        L = max(len(p) + len(t) for p, t in items) if grad else sum(map(len, items[order[i]]))
        ix = order[i:] if grad else order[i:i + max(1, tokens // L)]
        i += len(ix)
        ids, ok, pos = pad([items[j][0] + items[j][1] for j in ix], net.dev)
        E.own = torch.tensor([own[j] for j in ix], device=net.dev)
        T, w = ids.shape[1], torch.zeros_like(ok)
        for a, j in enumerate(ix):
            w[a, T - len(items[j][1]) - 1:T - 1] = True
        y, row = ids.roll(-1, 1)[w], torch.arange(len(ix), device=net.dev)[:, None].expand_as(w)[w]
        hs = net.run(ids, ok, pos)
        out = []
        for x in (hs[-1:] if grad else hs):
            lp = -F.cross_entropy(net.head(x[w]).float(), y, reduction='none')
            out.append(torch.zeros(len(ix), device=net.dev).index_add(0, row, lp))
        E.own = None
        if grad:
            return out[-1]
        S = torch.stack(out, -1).cpu().tolist()
        for a, j in enumerate(ix):
            res[j] = S[a]
    return res


def job_v(net, tok, a, log, path, inp):
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    C = sorted(json.load(open(inp[0])), key=lambda r: h('cf', r['case_id']))[:40 if a.limit else 3000]
    pre = [] if net.loop is False else [0] if tok.bos_token_id is None else [tok.bos_token_id]
    items, key = [], []
    for c, r in enumerate(C):
        q = r['requested_rewrite']
        for kind, L in (('direct', [q['prompt'].format(q['subject'])]), ('para', r['paraphrase_prompts']), ('near', r['neighborhood_prompts'])):
            for i, p in enumerate(L):
                for w in ('target_new', 'target_true'):
                    items.append((pre + enc(p), enc(' ' + q[w]['str']))); key.append((c, kind, i, w))
    st, zero = net.st, Edits(net, 0, 1, net.L[0][1].down_proj.in_features, net.dim, 0)
    st.on = ()
    pick = [j for j, k in enumerate(key) if k[1] == 'direct']
    s = seq_lp(net, zero, [items[j] for j in pick], [0] * len(pick))
    zero.h.remove()
    known = [c for c in range(len(C)) if s[2 * c + 1][-1] > s[2 * c][-1]][:a.limit or 256]
    log(f'v: {len(known)} edits, original preferred before the edit')
    slot = {c: i for i, c in enumerate(known)}
    J = [j for j, k in enumerate(key) if k[0] in slot]
    it, ky, ow = [items[j] for j in J], [key[j] for j in J], [slot[key[j][0]] for j in J]
    n = len(net.L)
    for layer in sorted({n // 4, n // 2, 3 * n // 4}):
        for ps in (('all', 'last', 'late', 'first') if net.loop else ('all',)):
            name = f'L{layer}_{ps}'
            if out_ok(path(name), inp, vars(a)):
                continue
            t0, rows = time.time(), []
            st.on = PASS[ps]
            E = Edits(net, layer, len(known), net.L[layer][1].down_proj.in_features, net.dim, 23)

            def ev(step):
                with torch.no_grad():
                    S = seq_lp(net, E, it, ow)
                rows.extend({'step': step, 'case': C[c]['case_id'], 'kind': kd, 'i': i, 'w': w[7:], 'lp': [round(v, 3) for v in x]} for (c, kd, i, w), x in zip(ky, S))
            ev(0)
            fit = [j for j, k in enumerate(ky) if k[1] == 'direct' and k[3] == 'target_new']
            opt = torch.optim.Adam([E.u, E.v], lr=a.lr)
            for s in range(CKPT_V[-1]):
                E.u.grad = E.v.grad = None
                lp = seq_lp(net, E, [it[j] for j in fit], [ow[j] for j in fit], grad=True)
                (-(lp * (lp < -0.05)).sum()).backward()
                opt.step()
                if s + 1 in CKPT_V:
                    ev(s + 1)
            E.h.remove()
            write_jsonl(path(name), rows); finalize(path(name), inp, vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
            log(f'{name}: rows={len(rows)} {time.time() - t0:.0f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--job', required=True, choices=['u', 'v'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    path = lambda n: os.path.join(OUT, a.job, a.model, n + '.jsonl')
    inp = [os.path.join(BASE, 'x', 'cf', 'counterfact.json')] if a.job == 'v' else sorted(glob.glob(os.path.join(BASE, 'x', 's_*', '*.parquet')) + glob.glob(os.path.join(BASE, 'x', 'arc', '*.parquet')) + glob.glob(os.path.join(BASE, 'x', 'obqa', '*.parquet')))
    assert inp and all(map(os.path.exists, inp))
    net = Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    (job_u if a.job == 'u' else job_v)(net, tok, a, log, path, inp)


if __name__ == '__main__':
    main()
