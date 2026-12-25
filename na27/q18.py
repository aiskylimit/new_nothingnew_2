"""a second task: short given solutions, loss at one pass count; evaluation at 2 and 4 passes on 400 held-out questions of the second task"""
import argparse, glob, os, re, time
import torch
import q6
from common import BASE, OUT, STOP_IDS, finalize, h, load_tok, model_path, out_ok, write_jsonl
from exp_a import strip_stop
from keep import KEEP
from q5 import load
from q9 import num
from q11 import gen, train
CAP, SEEDS, STEPS, BS, N_EV = 1024, (51, 52, 53), 128, 16, 400
# name: (loss pass, training task, evaluation passes)
ARMS = {'m4': (4, 'm', (2, 4)), 'm2': (2, 'm', (2,)), 'g4': (4, 'g', (2, 4))}


def box(s):
    i, d = s.rfind('\\boxed{'), 0
    for j in range(i + 6, len(s)) if i >= 0 else ():
        d += (s[j] == '{') - (s[j] == '}')
        if d == 0:
            return s[i + 7:j].replace('\\!', '').replace('\\$', '').replace(',', '').strip()
    return ''


def task():
    """whole-number answers, levels 1-3, no drawings, no repeated question; hash order, levels in turn while all three last"""
    import pandas as pd
    f = sorted(glob.glob(os.path.join(BASE, 'x', 'h_*', '*.parquet')))
    assert len(f) == 7, f
    R, seen = [], set()
    for x in f:
        for r in pd.read_parquet(x).to_dict('records'):
            g, k = box(r['solution']), ' '.join(r['problem'].split())
            if r['level'] in ('Level 1', 'Level 2', 'Level 3') and '[asy]' not in r['problem'] + r['solution'] and re.fullmatch(r'-?\d+', g) and k not in seen:
                seen.add(k)
                R.append({'q': r['problem'], 'gold': g, 'sol': r['solution'].strip(), 'level': int(r['level'][-1]), 'type': r['type']})
    R.sort(key=lambda r: h('q18', r['q']))
    L = {l: [r for r in R if r['level'] == l] for l in (1, 2, 3)}
    ev = [L[1 + i % 3][i // 3] for i in range(N_EV)]
    s = {r['q'] for r in ev}
    return f, ev, [r for r in R if r['q'] not in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)
    path = lambda n: os.path.join(OUT, 'k', a.model, n + '.jsonl')
    fs, ev, tr = task()
    f, raw = load('gsm')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    gold = lambda r: r['answer'].split('####')[1].strip().replace(',', '')
    sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + gold(r)
    n_ev, cap, gb = (a.limit, 48, float(os.environ.get('LP_KV_GB', '1'))) if a.limit else (N_EV, CAP, 32.0)
    ev, src = ev[:n_ev], fs + [f]
    net = q6.Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    end = [tok.convert_tokens_to_ids('<|im_end|>')]
    pair = lambda q, s: (q6.gsm_prompt(tok, q), tok(s, add_special_tokens=False)['input_ids'] + end)
    P = [q6.gsm_prompt(tok, r['q']) for r in ev]
    TR = {'m': [pair(r['q'], r['sol'] + '\nAnswer: ' + r['gold']) for r in tr], 'g': [pair(raw[600 + i]['question'], sol(raw[600 + i])) for i in KEEP[a.model]]}
    TR['m'] = [t for t in TR['m'] if len(t[1]) <= 600]
    ln = {k: round(sum(len(y) for _, y in v) / len(v), 1) for k, v in TR.items()}
    log(f"train {({k: len(v) for k, v in TR.items()})} mean target tokens {ln} eval {len(ev)}")

    def evl(name, on, ds, extra, t1):
        rows, sec = [], {}
        for d in ds:
            net.st.on, t0 = on, time.time()
            R, st = gen(net, P, d, cap, gb)
            sec[d] = [round(time.time() - t0, 1), st]
            X = [{'i': i, 'd': d, 'gold': r['gold'], 'level': r['level'], 'type': r['type'], 'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'n': len(x['ids']), 'finish': x['finish']} for i, (r, x) in enumerate(zip(ev, R))]
            rows += X
            log(f"{name} {d}: quick acc {sum(num(x['text']) == float(x['gold']) for x in X) / len(X):.3f} tokens {sum(x['n'] for x in X) / len(X):.0f} {sec[d][0]}s {st} steps")
        write_jsonl(path(name), rows)
        finalize(path(name), src, vars(a), rows=len(rows), sec=sec, total=round(time.time() - t1, 1), **extra)
    if not out_ok(path('base'), src, vars(a)):
        evl('base', '', (2, 4), {}, time.time())
    for seed in SEEDS[:1] if a.limit else SEEDS:
        for arm, (dep, data, ds) in ARMS.items():
            n, t1 = f'{arm}_{seed}', time.time()
            if out_ok(path(n), src, vars(a)):
                continue
            log(n)
            loss, ts = train(net, TR[data], (dep,), 'full', seed, 2 if a.limit else STEPS, 4 if a.limit else BS, log)
            evl(n, 'full', ds, {'loss': loss, 'train_sec': ts, 'questions': len(TR[data]), 'target_tokens': ln[data]}, t1)
            q6.drop_lora(net)
            net.st.on = ()


if __name__ == '__main__':
    main()
