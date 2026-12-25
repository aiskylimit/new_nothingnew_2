"""tune at 4 passes on short own, long own or given solutions of the SAME questions; evaluate at 2 and 4 passes"""
import argparse, json, os, re, time
import torch
import q6
from common import BASE, OUT, STOP_IDS, finalize, h, load_tok, model_path, out_ok, write_jsonl
from exp_a import strip_stop
from q5 import load
from q9 import num
from q11 import gen, train
CAP, SEEDS, STEPS, BS, N_EV = 1024, (61, 62, 63), 128, 16, 400
ARMS = ('short', 'long', 'ref')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)
    path = lambda n: os.path.join(OUT, 'k', a.model, n + '.jsonl')
    pf = os.path.join(BASE, 'out', 'r17', 'k', a.model, 'pairs.jsonl')
    pairs = [json.loads(l) for l in open(pf)]
    f, raw = load('gsm')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    gold = lambda r: r['answer'].split('####')[1].strip().replace(',', '')
    sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + gold(r)
    n_ev, cap, gb = (a.limit, 48, float(os.environ.get('LP_KV_GB', '1'))) if a.limit else (N_EV, CAP, 32.0)
    ev, src = raw[6000:6000 + n_ev], [f, pf]
    assert a.limit or len(pairs) >= 500
    assert all(raw[600 + p['i']]['question'] == p['question'] for p in pairs)
    clean = lambda t, g: t.split('Answer:')[0].rstrip() + '\nAnswer: ' + g
    net = q6.Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    end = [tok.convert_tokens_to_ids('<|im_end|>')]
    pair = lambda q, s: (q6.gsm_prompt(tok, q), tok(s, add_special_tokens=False)['input_ids'] + end)
    P = [q6.gsm_prompt(tok, r['question']) for r in ev]
    TR = {k: [pair(p['question'], clean(p[k], p['gold'])) for p in pairs] for k in ('short', 'long')}
    TR['ref'] = [pair(p['question'], sol(raw[600 + p['i']])) for p in pairs]
    ln = {k: round(sum(len(y) for _, y in v) / len(v), 1) for k, v in TR.items()}
    log(f"train {({k: len(v) for k, v in TR.items()})} mean target tokens {ln} eval {len(ev)}")

    def evl(name, on, ds, extra, t1):
        rows, sec = [], {}
        for d in ds:
            net.st.on, t0 = on, time.time()
            R, st = gen(net, P, d, cap, gb)
            sec[d] = [round(time.time() - t0, 1), st]
            X = [{'i': i, 'd': d, 'gold': gold(r), 'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'n': len(x['ids']), 'finish': x['finish']} for i, (r, x) in enumerate(zip(ev, R))]
            rows += X
            log(f"{name} {d}: quick acc {sum(num(x['text']) == float(x['gold']) for x in X) / len(X):.3f} tokens {sum(x['n'] for x in X) / len(X):.0f} {sec[d][0]}s {st} steps")
        write_jsonl(path(name), rows)
        finalize(path(name), src, vars(a), rows=len(rows), sec=sec, total=round(time.time() - t1, 1), **extra)
    if not out_ok(path('base'), src, vars(a)):
        evl('base', '', (2, 4), {}, time.time())
    for seed in SEEDS[:1] if a.limit else SEEDS:
        for arm in ARMS:
            n, t1 = f'{arm}_{seed}', time.time()
            if out_ok(path(n), src, vars(a)):
                continue
            log(n)
            loss, ts = train(net, TR[arm], (4,), 'full', seed, 2 if a.limit else STEPS, 4 if a.limit else BS, log)
            evl(n, 'full', (2, 4), {'loss': loss, 'train_sec': ts, 'questions': len(TR[arm]), 'target_tokens': ln[arm]}, t1)
            q6.drop_lora(net)
            net.st.on = ()


if __name__ == '__main__':
    main()
