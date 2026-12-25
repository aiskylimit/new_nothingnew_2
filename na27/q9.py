"""GSM8K: tuning on short (given) against long (the model's own 4-loop) solutions of the SAME questions; 2- and 4-loop generation"""
import argparse, json, os, re, time
import torch
import q6
from common import OUT, STOP_IDS, finalize, h, load_tok, model_path, out_ok, write_jsonl
from exp_a import strip_stop
from q5 import load
q6.CKPT_U = (128,)
CAP, N_EV, N_TR, STEPS = 1024, 400, 1600, 128
ARMS = [(d, a, s) for s in (23, 24, 25) for d, a in (('short', 'shared'), ('long', 'shared'), ('short', 'joint'))]


def num(t):
    x = re.findall(r'-?\d[\d,]*\.?\d*', t.split('Answer:')[-1])
    v = x[0 if 'Answer:' in t else -1].replace(',', '').rstrip('.') if x else None
    return float(v) if v else None


def gen(net, tok, P, d, cap):
    from engine import Engine
    from pick import Greedy
    e, c = Engine.__new__(Engine), net.m.c
    e.m, e.dev, e.dtype, e.log = net.m, net.dev, net.dtype, print
    per = 2 * c['num_key_value_heads'] * c['head_dim'] * net.m.n_layers * net.m.n_loops * torch.finfo(net.dtype).bits // 8
    e.kv_token_budget = int(os.environ.get('LP_KV_GB', '32')) * 2 ** 30 // per
    R = e.generate(P, cap, Greedy(d), loops_needed=(d,), stop_ids=STOP_IDS, n_loops=d)
    return [{'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'n': len(x['ids']), 'finish': x['finish']} for x in R]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    path = lambda n: os.path.join(OUT, 'g', a.model, n + '.jsonl')
    f, raw = load('gsm')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    gold = lambda r: r['answer'].split('####')[1].strip().replace(',', '')
    sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + gold(r)
    n_ev, n_tr, steps, bs, cap = (4, 8, 2, 4, 48) if a.limit else (N_EV, N_TR, STEPS, 16, CAP)
    net = q6.Net(a.model, a.device, torch.float32 if a.device == 'cpu' else torch.bfloat16)
    tok = load_tok(model_path(a.model))
    ev, tr = raw[:n_ev], raw[600:600 + n_tr]
    pr = lambda R: [q6.gsm_prompt(tok, r['question']) for r in R]

    def evl(name, extra):
        t0, rows = time.time(), []
        for d in (2, 4):
            with torch.no_grad():
                rows += [{'i': i, 'd': d, 'gold': gold(r), **x} for i, (r, x) in enumerate(zip(ev, gen(net, tok, pr(ev), d, cap)))]
        write_jsonl(path(name), rows); finalize(path(name), [f], vars(a), rows=len(rows), sec=round(time.time() - t0, 1), **extra)
        acc = {d: sum(num(r['text']) == float(r['gold']) for r in rows if r['d'] == d) / n_ev for d in (2, 4)}
        log(f"{name}: acc 2 loops {acc[2]:.3f}, 4 loops {acc[4]:.3f}, tokens {sum(r['n'] for r in rows) / len(rows):.0f}, {time.time() - t0:.0f}s")
    if not out_ok(path('base'), [f], vars(a)):
        evl('base', {})
    if not out_ok(path('own'), [f], vars(a)):
        t0 = time.time()
        with torch.no_grad():
            X = gen(net, tok, pr(tr), 4, 16 if a.limit else 512)
        rows = [{'i': i, 'gold': gold(r), **x} for i, (r, x) in enumerate(zip(tr, X))]
        write_jsonl(path('own'), rows); finalize(path('own'), [f], vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
        log(f'own: {time.time() - t0:.0f}s')
    own = [json.loads(l) for l in open(path('own'))]
    keep = [r['i'] for r in own if a.limit or (r['finish'] == 'stop' and num(r['text']) == float(r['gold']))]
    end = [tok.convert_tokens_to_ids('<|im_end|>')]
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids'] + end
    P = pr(tr)
    clean = lambda t: t.split('Answer:')[0].rstrip()
    T = {'short': [(P[i], enc(sol(tr[i]))) for i in keep], 'long': [(P[i], enc(clean(own[i]['text']) + '\nAnswer: ' + gold(tr[i]))) for i in keep]}
    ln = {k: sum(len(y) for _, y in v) / len(v) for k, v in T.items()}
    log(f'{len(keep)} training questions, mean target tokens {ln}')
    for d, arm, seed in ARMS[:3] if a.limit else ARMS:
        n = f'{d}_{arm}_{seed}'
        if out_ok(path(n), [f], vars(a)):
            continue
        log(n)
        q6.train(net, T[d], arm, seed, steps, bs, lambda s: evl(n, {'target_tokens': ln[d], 'questions': len(keep)}) if s == steps else None, log)
        q6.drop_lora(net); net.st.on = ()


if __name__ == '__main__':
    main()
