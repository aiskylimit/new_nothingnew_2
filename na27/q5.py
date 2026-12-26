import argparse, glob, os, time
import torch
from common import BASE, OUT, STOP_IDS, chat_ids, finalize, h, load_tok, model_path, out_ok, write_jsonl
from core import left_pad
from exp_a import strip_stop
from pick import Greedy, PairI
SETS = {'mmlu': 1531, 'csqa': 1221, 'boolq': 1000, 'hswag': 1000, 'wino': 1267}
LET = 'ABCDE'
MATH_NEW = 400


def fmt(s, r):
    if s == 'mmlu':
        return r['question'], list(r['choices']), int(r['answer']), r['subject']
    if s == 'csqa':
        return r['question'], list(r['choices']['text']), list(r['choices']['label']).index(r['answerKey']), ''
    if s == 'boolq':
        return r['passage'] + '\nQuestion: ' + r['question'] + '?', ['yes', 'no'], 0 if r['answer'] else 1, ''
    if s == 'hswag':
        return 'Choose the best continuation.\n' + r['ctx'], list(r['endings']), int(r['label']), r['activity_label']
    return 'Which option fills the blank?\n' + r['sentence'], [r['option1'], r['option2']], int(r['answer']) - 1, ''


def load(s):
    import pandas as pd
    f = glob.glob(os.path.join(BASE, 'x', 's_' + s, '*.parquet'))
    assert len(f) == 1, (s, f)
    return f[0], pd.read_parquet(f[0]).to_dict('records')


@torch.no_grad()
def letters(eng, P, ids, k):
    """last-position log-probabilities of the letters, all depths, one pass per prompt"""
    m, res = eng.m, [None] * len(P)
    for idx in eng.batches(P, 1, max_rows=512):
        t, ok, pos = (x.to(eng.dev) for x in left_pad([P[i] for i in idx], 0))
        hs, _ = m.step(t, pos, m.new_cache(*t.shape, eng.dev, eng.dtype), 0, ok)
        L = torch.stack([torch.log_softmax(m.lm_head(x[:, -1]).float(), -1)[:, ids] for x in hs[:m.n_loops]], -1).cpu()
        for j, i in enumerate(idx):
            res[i] = L[j, :k[i]].tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--job', required=True, choices=['m', 'w'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    names = list(SETS) if a.job == 'm' else ['d2', 'd3', 'd4', 's1', 's2', 's3']
    path = lambda n: os.path.join(OUT, a.job, a.model, n + '.jsonl')
    src = lambda n: [load(n)[0]] if a.job == 'm' else [load('gsm')[0]]
    todo = [n for n in names if not out_ok(path(n), src(n), vars(a))]
    if not todo:
        return log('all valid')
    from engine import Engine
    eng = Engine(model_path(a.model), device=a.device, dtype=torch.float32 if a.device == 'cpu' else torch.bfloat16, log=log)
    tok = load_tok(model_path(a.model))
    ids = [tok(c, add_special_tokens=False)['input_ids'] for c in LET]
    assert all(len(x) == 1 for x in ids)
    ids = [x[0] for x in ids]
    for n in todo:
        t0 = time.time()
        if a.job == 'm':
            D = sorted(enumerate(load(n)[1]), key=lambda t: h('s4', n, t[0]))[:a.limit or SETS[n]]
            rows, P = [], []
            for i, r in D:
                q, o, g, grp = fmt(n, r)
                for rev in (0, 1):
                    x = o[::-1] if rev else o
                    P.append(chat_ids(tok, q + '\n' + '\n'.join(f'{c}. {y}' for c, y in zip(LET, x)) + '\nAnswer with the letter only.'))
                    rows.append({'id': i, 'rev': rev, 'k': len(o), 'gold': len(o) - 1 - g if rev else g, 'grp': grp})
            for r, l in zip(rows, letters(eng, P, ids, [r['k'] for r in rows])):
                r['lp'] = l
        else:
            D = sorted(enumerate(load('gsm')[1]), key=lambda t: h('s4', 'gsm', t[0]))[:a.limit or 600]
            P = [chat_ids(tok, r['question'] + '\nSolve step by step. End with "Answer: " and the number.') for _, r in D]
            kw = dict(stop_ids=STOP_IDS, progress_every=5)
            mx = 24 if a.limit else MATH_NEW
            if n[0] == 'd':
                res = eng.generate(P, mx, Greedy(int(n[1])), loops_needed=(int(n[1]),), n_loops=int(n[1]), **kw)
            else:
                ch = PairI([{'ns_pair': '', 'ns_row': f's4|{a.model}|{n}|{i}'} for i, _ in D], T=0.7, top_p=0.95)
                res = eng.generate(P, mx, ch, loops_needed=(4,), **kw)
            rows = [{'id': i, 'gold': r['answer'].split('####')[1].strip().replace(',', ''), 'text': tok.decode(strip_stop(x['ids'], STOP_IDS)), 'finish': x['finish'], 'n_new': x['n_new']} for (i, r), x in zip(D, res)]
        write_jsonl(path(n), rows)
        finalize(path(n), src(n), vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
        log(f'{a.model} {a.job} {n}: rows={len(rows)} {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
