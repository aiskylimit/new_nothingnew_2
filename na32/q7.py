import argparse, glob, json, os, random, re, time
import torch
from common import BASE, OUT, STOP_IDS, chat_ids, finalize, h, load_tok, model_path, out_ok, read_jsonl, write_jsonl
from core import left_pad
from exp_a import strip_stop
from pick import Greedy
PREV = os.environ.get('LP_PREV', os.path.join(BASE, 'prev'))
TASKS = {'sst': ('sentence', 'label', ['negative', 'positive']), 'ag': ('text', 'label', ['world', 'sports', 'business', 'technology'])}
CODES = ('A', 'B', 'C', 'D')


@torch.no_grad()
def run(m, ids, ok, pos, dtype, block=None, at=()):
    """Core.step from an empty cache; key positions in block (B,T) are hidden from other positions in passes `at` (1-based)"""
    B, T = ids.shape
    cache, x = m.new_cache(B, T, ids.device, dtype), m.embed_tokens(ids)
    cos, sin = m._cos_sin(pos, x.dtype)
    eye = torch.eye(T, dtype=torch.bool, device=ids.device)[None, None]

    def mk(k):
        a = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()[None, None] & k[:, None, None]
        return a | eye & (~a.any(-1, keepdim=True) | ok[:, None, :, None])
    M0, M1 = mk(ok), mk(ok & ~block) if at else None
    hs = []
    for u in range(m.n_loops):
        for li, layer in enumerate(m.layers):
            x = layer(x, cos, sin, cache[u][li], 0, M1 if u + 1 in at else M0)
        x = m.norm(x)
        hs.append(x)
    return hs


@torch.no_grad()
def last_lp(eng, P, cand, blocks=None, at=()):
    """log-probabilities of candidate first tokens at the last position, every depth"""
    res = [None] * len(P)
    for idx in eng.batches(P, 1, max_rows=256):
        t, ok, pos = (x.to(eng.dev) for x in left_pad([P[i] for i in idx], 0))
        b = torch.zeros_like(ok)
        if at:
            for r, i in enumerate(idx):
                b[r, [t.shape[1] - len(P[i]) + j for j in blocks[i]]] = True
        hs = run(eng.m, t, ok, pos, eng.dtype, b, at)
        L = torch.stack([torch.log_softmax(eng.m.lm_head(x[:, -1]).float(), -1) for x in hs], -1)
        for r, i in enumerate(idx):
            res[i] = [[round(v, 4) for v in y] for y in L[r, cand[i]].cpu().tolist()]
    return res


def job_c(eng, tok, a, name):
    """name = task_codebook; labels taught by 8 balanced demonstrations"""
    import pandas as pd
    task, book = name.split('_')
    f, y, W = TASKS[task]
    D = pd.read_parquet(src_c(task)).to_dict('records')
    D = [r for _, r in sorted(enumerate(D), key=lambda t: h('c6', task, t[0]))[:6000] if 20 <= len(r[f]) <= 400]
    n = len(W)
    q = [r for c in range(n) for r in [r for r in D if r[y] == c][:(a.limit or 400) // n]]
    pool = [[r for r in D if r[y] == c][400:900] for c in range(n)]
    P, C, B1, B2, rows = [], [], [], [], []
    for i, r in enumerate(q):
        R = random.Random(h('c6', task, 'demo', i))
        dem = [x for c in range(n) for x in R.sample(pool[c], 8 // n)]
        R.shuffle(dem)
        k = R.randrange(1, n)
        perm = [(c + k) % n for c in range(n)]
        lab = {'canon': W, 'perm': [W[j] for j in perm], 'code1': list(CODES[:n]), 'code2': [CODES[j] for j in perm]}[book]
        txt = 'Learn the labels from the examples, then label the last text. Answer with the label only.\n\n' + ''.join(f'Text: {" ".join(x[f].split())}\nLabel: {lab[x[y]]}\n\n' for x in dem) + f'Text: {" ".join(r[f].split())}\nLabel:'
        s = tok.apply_chat_template([{'role': 'user', 'content': txt}], add_generation_prompt=True, tokenize=False)
        e = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        spans, p = [], s.index('Text: ')
        for x in dem:
            p = s.index('\nLabel: ', p)
            spans.append((p + 8, p + 8 + len(lab[x[y]])))
            p += 8
        lb = [j for j, (u, v) in enumerate(e['offset_mapping']) if v > u and any(u < z and v > w for w, z in spans)]
        first = {c: j for c in range(8) for j, (u, v) in enumerate(e['offset_mapping']) if u <= spans[c][0] < v}
        free = [j for j, (u, v) in enumerate(e['offset_mapping']) if v > u and s.index('Text: ') < u < spans[-1][0] and j not in lb and j + 1 not in lb and j - 1 not in lb]
        assert len(lb) >= 8 and len(first) == 8
        P.append(e['input_ids']); C.append([tok(w, add_special_tokens=False)['input_ids'][0] for w in lab]); B1.append(lb); B2.append(sorted(R.sample(free, len(lb))))
        assert len(set(C[-1])) == n
        rows.append({'i': i, 'gold': int(r[y]), 'perm': perm, 'nlab': len(lb)})
    for key, bl, at in [('lp', None, ())] + [(f'{t}{u}', b, (u,)) for u in (1, 2, 3, 4) for t, b in (('L', B1), ('R', B2))] + [('Lall', B1, (1, 2, 3, 4))]:
        for r, l in zip(rows, last_lp(eng, P, C, bl, at)):
            r[key] = l if key == 'lp' else [[y[-1]] for y in l]
    return rows


NAMES = 'Anna Boris Carla David Elena Felix Grace Henry Irene Jonas Karen Louis'.split()
VAL = {'day': 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split(), 'time': ['5 pm', '6 pm', '7 pm', '8 pm', '9 pm', '10 pm'], 'city': 'Paris London Berlin Madrid Rome Vienna Oslo Lisbon'.split()}
FILL = [('What should I pack for a short trip?', 'Light clothes, a charger and your documents.'), ('Is it usual to tip at restaurants?', 'It depends on the country; about ten percent is common.'), ('How early should I arrive?', 'About ten minutes before the start.')]


def job_s(eng, tok, a, name):
    """name = <bookings>_<filler turns>; one slot of one booking is corrected (twice when bookings = 4)"""
    nb, nf = map(int, name.split('_'))
    P, rows = [], []
    for i in range(a.limit or 400):
        R = random.Random(h('s6', i, nb))
        who = R.sample(NAMES, nb)
        st = {w: {k: R.choice(v) for k, v in VAL.items()} for w in who}
        w, k = R.choice(who), R.choice(list(VAL))
        seq = R.sample([v for v in VAL[k] if v != st[w][k]], 2 if nb == 4 else 1)
        old = [st[w][k]] + seq[:-1]
        k2 = R.choice([z for z in VAL if z != k])
        M = [{'role': 'user', 'content': 'Please note these dinner bookings.\n' + '\n'.join(f'{x}: {st[x]["day"]}, {st[x]["time"]}, {st[x]["city"]}' for x in who)}, {'role': 'assistant', 'content': 'Noted.'}]
        for v in seq:
            M += [{'role': 'user', 'content': f'Change the {k} for {w} to {v}.'}, {'role': 'assistant', 'content': 'Done.'}]
        for q, r in FILL[:nf]:
            M += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': r}]
        for kind, z, g in (('changed', k, seq[-1]), ('kept', k2, st[w][k2])):
            s = tok.apply_chat_template(M + [{'role': 'user', 'content': f'What is the {z} for {w} now? Answer with the value only.'}], add_generation_prompt=True, tokenize=False)
            P.append(tok(s, add_special_tokens=False)['input_ids'])
            rows.append({'i': i, 'kind': kind, 'slot': z, 'gold': g, 'old': old if kind == 'changed' else [], 'all': VAL[z]})
    for d in (2, 3, 4):
        for r, x in zip(rows, eng.generate(P, 12, Greedy(d), loops_needed=(d,), stop_ids=STOP_IDS, n_loops=d)):
            r[f'd{d}'] = tok.decode(strip_stop(x['ids'], STOP_IDS))
    return rows


def final(t):
    x = re.findall(r'-?\d[\d,]*\.?\d*', t.split('Answer:')[-1]) if 'Answer:' in t else []
    return x[0].replace(',', '').rstrip('.') if x else None


def job_k(eng, tok, a, name):
    """yes/no check of the solutions written by the previous run; all depths in one pass"""
    import pandas as pd
    Q = pd.read_parquet(src('gsm')).to_dict('records')
    P, rows = [], []
    yes, no = (tok(w, add_special_tokens=False)['input_ids'][0] for w in ('Yes', 'No'))
    for n in ('d2', 'd3', 'd4', 's1', 's2', 's3'):
        for r in read_jsonl(os.path.join(PREV, 'w', a.model, n + '.jsonl'))[:a.limit or 600]:
            v = final(r['text'])
            rows.append({'id': r['id'], 'arm': n, 'gold': r['gold'], 'ans': v, 'finish': r['finish'], 'n_new': r['n_new']})
            q = Q[r['id']]
            assert q['answer'].split('####')[1].strip().replace(',', '') == r['gold']
            P.append(chat_ids(tok, f'Question: {q["question"]}\n\nProposed solution:\n{r["text"].strip()}\n\nIs the final answer of the proposed solution correct? Answer Yes or No.'))
    for r, l in zip(rows, last_lp(eng, P, [[yes, no]] * len(P))):
        r['lp'] = l
    return rows


def src(s, pre='s_'):
    f = glob.glob(os.path.join(BASE, 'x', pre + s, '*.parquet'))
    assert len(f) == 1, (s, f)
    return f[0]


src_c = lambda t: src(t, 'c_')
JOBS = {'c': (job_c, [f'{t}_{b}' for t in TASKS for b in ('canon', 'perm', 'code1', 'code2')]), 's': (job_s, ['1_0', '1_3', '4_0', '4_3']), 'k': (job_k, ['check'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--job', required=True, choices=list(JOBS))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    fn, names = JOBS[a.job]
    path = lambda n: os.path.join(OUT, a.job, a.model, n + '.jsonl')
    inp = lambda n: [src_c(n.split('_')[0])] if a.job == 'c' else [] if a.job == 's' else [src('gsm')] + [os.path.join(PREV, 'w', a.model, x + '.jsonl') for x in ('d2', 'd3', 'd4', 's1', 's2', 's3')]
    todo = [n for n in names if not out_ok(path(n), inp(n), vars(a))]
    if not todo:
        return log('all valid')
    from engine import Engine
    eng = Engine(model_path(a.model), device=a.device, dtype=torch.float32 if a.device == 'cpu' else torch.bfloat16, log=log)
    tok = load_tok(model_path(a.model))
    for n in todo:
        t0 = time.time()
        rows = fn(eng, tok, a, n)
        write_jsonl(path(n), rows)
        finalize(path(n), inp(n), vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
        log(f'{a.model} {a.job} {n}: rows={len(rows)} {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
