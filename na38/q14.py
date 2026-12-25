"""tune at 4 passes on the own answers (long) or two rewrites of the SAME answers (same length, short); evaluate at 2 and 4 passes on another task, two prompts, then on the training task"""
import argparse, glob, json, os, re, time
import torch
import torch.nn.functional as F
import q6
from common import BASE, OUT, STOP_IDS, chat_ids, finalize, h, load_tok, model_path, out_ok, read_jsonl, write_jsonl
from exp_a import strip_stop
from q5 import load
from q11 import gen, mods
CAP, SEEDS, STEPS, BS, MINROWS, EPE = 1024, (31, 32, 33), 128, 16, 500, 300
P = {'full': '\nSolve step by step and show all the work. End with "Answer: " and the number.',
     'brief': '\nSolve briefly and show only the necessary calculations. End with "Answer: " and the number.'}


def box(s):
    i, d = s.rfind('\\boxed{'), 0
    for j in range(i + 6, len(s)) if i >= 0 else ():
        d += (s[j] == '{') - (s[j] == '}')
        if d == 0:
            return s[i + 7:j].replace('\\!', '').replace('\\$', '').replace(',', '').strip()
    return ''


def other_task(n):
    """whole-number answers, levels 1-3, no drawings; n questions, equal parts per level, by hash"""
    import pandas as pd
    f = sorted(glob.glob(os.path.join(BASE, 'x', 'h_*', '*.parquet')))
    assert len(f) == 7, f
    R = [r for x in f for r in pd.read_parquet(x).to_dict('records')]
    R = [{'q': r['problem'], 'gold': box(r['solution']), 'level': int(r['level'][-1]), 'type': r['type']} for r in R if r['level'] in ('Level 1', 'Level 2', 'Level 3') and '[asy]' not in r['problem'] and re.fullmatch(r'-?\d+', box(r['solution']))]
    R.sort(key=lambda r: h('q14', r['q']))
    L = {l: [r for r in R if r['level'] == l] for l in (1, 2, 3)}
    return f, [L[1 + i % 3][i // 3] for i in range(n)]


def train(net, tr, seed, steps, bs, log):
    """same optimiser, order and start for both versions; every example has weight 1/bs, whatever its length"""
    par = q6.add_lora(net, seed)
    net.st.on = 'full'
    opt = torch.optim.AdamW(par, lr=2e-4, weight_decay=0.0)
    order, t0 = sorted(range(len(tr)), key=lambda i: h('tr', seed, i)), time.time()
    for s in range(steps):
        B = [tr[order[(s * bs + j) % len(order)]] for j in range(bs)]
        for q in opt.param_groups:
            q['lr'] = 2e-4 * min(1, (s + 1) / 10)
        opt.zero_grad(set_to_none=True)
        B.sort(key=lambda t: len(t[0]) + len(t[1]))
        tot = 0.0
        for c in range(0, len(B), q6.MB):
            b = B[c:c + q6.MB]
            ids, ok, pos = q6.pad([p + a for p, a in b], net.dev)
            T, w, wt = ids.shape[1], torch.zeros_like(ok), []
            for j, (p, a) in enumerate(b):
                w[j, T - len(a) - 1:T - 1] = True
                wt += [1.0 / len(a) / bs] * len(a)
            hs = net.run(ids, ok, pos, loops=4)
            loss = (F.cross_entropy(net.head(hs[3][w]).float(), ids.roll(-1, 1)[w], reduction='none') * torch.tensor(wt, device=net.dev)).sum()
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
    rows = read_jsonl(path('short'))
    if len(rows) < (2 if a.limit else MINROWS):
        log(f'only {len(rows)} shared examples: stop')
        return
    f, raw = load('gsm')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    n_ev, cap, gb = (a.limit, 48, float(os.environ.get('LP_KV_GB', '1'))) if a.limit else (EPE, CAP, 32.0)
    fs, M = other_task(n_ev)
    G = [{'q': r['question'], 'gold': r['answer'].split('####')[1].strip().replace(',', '')} for r in raw[6000:6000 + n_ev]]
    net = q6.Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    end = [tok.convert_tokens_to_ids('<|im_end|>')]
    TR = {k: [(q6.gsm_prompt(tok, raw[600 + r['i']]['question']), tok(r[k] + '\nAnswer: ' + r['gold'], add_special_tokens=False)['input_ids'] + end) for r in rows] for k in ('long', 'same', 'short')}
    ln = {k: round(sum(len(y) for _, y in v) / len(v), 1) for k, v in TR.items()}
    log(f'{len(rows)} shared examples, mean target tokens {ln}')
    CELLS = [('m_full', M, [chat_ids(tok, r['q'] + P['full']) for r in M]), ('m_brief', M, [chat_ids(tok, r['q'] + P['brief']) for r in M]), ('g', G, [q6.gsm_prompt(tok, r['q']) for r in G])]
    src = fs + [f, path('short')]

    def evl(name, extra, t1, skip=()):
        out, sec = [], {}
        for c, S, X in CELLS:
            if c in skip:
                continue
            for d in (2, 4):
                t0 = time.time()
                R, st = gen(net, X, d, cap, gb)
                sec[f'{c}{d}'] = [round(time.time() - t0, 1), st]
                out += [{'c': c, 'd': d, 'i': i, 'gold': r['gold'], 'level': r.get('level'), 'type': r.get('type'), 'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'n': len(x['ids']), 'finish': x['finish']} for i, (r, x) in enumerate(zip(S, R))]
                log(f"{name} {c} {d}: tokens {sum(x['n'] for x in out[-len(S):]) / len(S):.0f} {sec[f'{c}{d}'][0]}s {st} steps")
        write_jsonl(path(name), out)
        finalize(path(name), src, vars(a), rows=len(out), sec=sec, total=round(time.time() - t1, 1), **extra)
    if not out_ok(path('base'), src, vars(a)):
        net.st.on = ()
        evl('base', {}, time.time())
    for seed in SEEDS[:1] if a.limit else SEEDS:
        for arm in ('short', 'same', 'long'):
            n, t1 = f't{arm}_{seed}', time.time()
            if out_ok(path(n), src, vars(a)):
                continue
            log(n)
            loss, ts = train(net, TR[arm], seed, 2 if a.limit else STEPS, 2 if a.limit else BS, log)
            evl(n, {'loss': loss, 'train_sec': ts, 'examples': len(rows), 'target_tokens': ln[arm]}, t1, ('m_brief',) if arm == 'long' else ())
            q6.drop_lora(net)
            net.st.on = ()


if __name__ == '__main__':
    main()
