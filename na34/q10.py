"""GSM8K: samples written at 2, 3 or 4 loops, each checked once at every depth; votes are formed offline"""
import argparse, os, time
import torch
from common import OUT, STOP_IDS, chat_ids, finalize, h, load_tok, model_path, out_ok, read_jsonl, write_jsonl
from exp_a import strip_stop
from pick import PairI
from q5 import load
from q7 import last_lp
FROM, N, K, CAP = 5000, 600, 8, 640


class At(PairI):
    """nucleus sampling (T .7, top-p .95) from the output of one loop"""

    def __init__(self, meta, loop):
        super().__init__(meta, T=0.7, top_p=0.95)
        self.d = loop

    def __call__(self, ctx):
        return self.independent(self.target(ctx, loop=self.d), ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    path = lambda n: os.path.join(OUT, 'd', a.model, n + '.jsonl')
    f, raw = load('gsm')
    D = sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))[FROM:FROM + (a.limit or N)]
    from engine import Engine
    os.environ.setdefault('LP_KV_TOKENS', '20000')
    eng = Engine(model_path(a.model), device=a.device, dtype=torch.float32 if a.device == 'cpu' else torch.bfloat16, log=log)
    c, m = eng.m.c, eng.m
    tok = load_tok(model_path(a.model))
    P = [chat_ids(tok, r['question'] + '\nSolve step by step. End with "Answer: " and the number.') for _, r in D]
    per = 2 * c['num_key_value_heads'] * c['head_dim'] * m.n_layers * torch.finfo(eng.dtype).bits // 8
    yn = [tok(w, add_special_tokens=False)['input_ids'][0] for w in ('Yes', 'No')]
    for k in range(1 if a.limit else K):
        for d in (2, 3, 4):
            n = f'd{d}_{k}'
            if out_ok(path(n), [f], vars(a)):
                continue
            t0 = time.time()
            eng.kv_token_budget = int(float(os.environ.get('LP_KV_GB', '45')) * 2 ** 30 / (per * d))
            R = eng.generate(P, 24 if a.limit else CAP, At([{'ns_pair': '', 'ns_row': f's10|{a.model}|{n}|{i}'} for i, _ in D], d), loops_needed=(d,), stop_ids=STOP_IDS, n_loops=d)
            t1 = time.time()
            T = [tok.decode(strip_stop(x['ids'], STOP_IDS)) for x in R]
            Q = [chat_ids(tok, f'Question: {r["question"]}\n\nProposed solution:\n{t.strip()}\n\nIs the final answer of the proposed solution correct? Answer Yes or No.') for (_, r), t in zip(D, T)]
            eng.kv_token_budget = int(float(os.environ.get('LP_KV_GB', '45')) * 2 ** 30 / (per * 4))
            L = last_lp(eng, Q, [yn] * len(Q))
            rows = [{'id': i, 'gold': r['answer'].split('####')[1].strip().replace(',', ''), 'text': t, 'finish': x['finish'], 'n': x['n_new'], 'np': len(p), 'nq': len(q), 'lp': l} for (i, r), t, x, p, q, l in zip(D, T, R, P, Q, L)]
            write_jsonl(path(n), rows)
            finalize(path(n), [f], vars(a), rows=len(rows), gen_sec=round(t1 - t0, 1), check_sec=round(time.time() - t1, 1))
            log(f'{n}: write {t1 - t0:.0f}s, check {time.time() - t1:.0f}s')


if __name__ == '__main__':
    main()
