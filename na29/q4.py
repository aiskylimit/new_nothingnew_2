import argparse, glob, gzip, json, os, time
import torch
from common import A_MAX_NEW, A_SUFFIX, BASE, OUT, STOP_IDS, chat_ids, finalize, h, load_tok, model_path, norm_answer, out_ok, read_jsonl, write_jsonl
from exp_a import newline_ids, strip_stop
from pick import Greedy
NS = (2, 4, 8, 16)
NEG = {'g': ('some', 'other', 'noq', 'nor'), 'n': ('noq', 'nor')}
AL = {'g': {'some': (0.5, 1.0, 2.0), 'other': (1.0,), 'noq': (1.0,), 'nor': (0.5, 1.0)}, 'n': {'noq': (0.5, 1.0, 2.0), 'nor': (0.5, 1.0)}}


class Two:
    """rows come in twos (real, contrast) and share every new token"""

    def __init__(self, a, loop=4):
        self.a, self.loop = a, loop

    def __call__(self, ctx):
        z = torch.log_softmax(ctx['logits'][self.loop], -1)
        s = (1 + self.a) * z[0::2] - self.a * z[1::2]
        return s.argmax(-1).repeat_interleave(2)


def groups(qs):
    by = {}
    for q in qs:
        al = sorted((x for x in q['answers'] if norm_answer(x)), key=lambda x: (len(x), x))
        if q['subj'] in q['question'] and al:
            by.setdefault(q['prop'], []).append({**q, 'al': al, 'ns': {norm_answer(x) for x in al}})
    out = []
    for p in sorted(by):
        L = sorted(by[p], key=lambda q: h('g3', q['qid']))
        while True:
            g, seen, subj, rest = [], set(), set(), []
            for q in L:
                if len(g) < 16 and not (q['ns'] & seen) and q['subj'] not in subj:
                    g.append(q); seen |= q['ns']; subj.add(q['subj'])
                else:
                    rest.append(q)
            if len(g) < 16:
                break
            ids = {q['qid'] for q in g}
            pool = [q for q in by[p] if q['qid'] not in ids and q['subj'] not in subj]
            out.append((p, g, pool))
            L = rest
    return out


def items_g(qs, limit):
    out = []
    for p, g, pool in groups(qs):
        for i in sorted(range(16), key=lambda i: h('g3q', g[i]['qid']))[:4]:
            q = g[i]
            rest = sorted((x for j, x in enumerate(g) if j != i), key=lambda x: h('g3r', q['qid'], x['qid']))
            other = min(pool or rest, key=lambda x: h('g3o', q['qid'], x['qid']))
            for n in NS:
                R = [q] + rest[:n - 1]
                for sw in (0, 1):
                    a = [x['al'][0] for x in R]
                    a = a[1:] + a[:1] if sw else a
                    rec = sorted(zip(R, a), key=lambda t: h('g3p', q['qid'], n, t[0]['qid']))
                    out.append({'id': q['qid'], 'grp': g[0]['qid'], 'prop': p, 'bin': q['pop_bin'], 'n': n, 'sw': sw, 'pos': [x['qid'] for x, _ in rec].index(q['qid']), 'gold': [a[0]], 'wrong': a[1:],
                                'rec': ''.join(f"Record {k + 1}: {x['question']} {y}\n" for k, (x, y) in enumerate(rec)) + 'Use only these records. ', 'rule': '',
                                'q': q['question'], 'some': q['question'].replace(q['subj'], 'someone'), 'other': other['question']})
    if limit:
        out = out[:limit]
    return out


def items_n(limit):
    out = []
    for f in sorted(glob.glob(os.path.join(BASE, 'x', 'nqd', '*.jsonl.gz'))):
        pos = int(os.path.basename(f).split('_at_')[1].split('.')[0])
        for i, l in enumerate(gzip.open(f, 'rt')):
            r = json.loads(l)
            d = ''.join(f"Document [{k + 1}](Title: {c['title']}) {c['text']}\n" for k, c in enumerate(r['ctxs']))
            out.append({'id': i, 'pos': pos, 'gold': r['answers'], 'wrong': [], 'n': len(r['ctxs']), 'rec': d + 'Use only these documents. ', 'q': r['question'].strip().rstrip('?').capitalize() + '?'})
    keep = set(sorted({r['id'] for r in out}, key=lambda i: h('nq3', i))[:limit or 600])
    return [r for r in out if r['id'] in keep]


def prompt(tok, r, v):
    rec, q = r['rec'], r['q']
    if v in ('some', 'other'):
        q = r[v]
    elif v == 'noq':
        q = 'Answer the question.'
    elif v == 'nor':
        rec = ''
    return chat_ids(tok, rec + q + ' ' + A_SUFFIX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--job', required=True, choices=['g', 'n'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    pf = os.path.join(BASE, 'out', 'r2', 'prompts', 'popqa_dev.jsonl')
    inp = [pf] if a.job == 'g' else sorted(glob.glob(os.path.join(BASE, 'x', 'nqd', '*.jsonl.gz')))
    if not inp:
        raise SystemExit('no input files')
    I = items_g(read_jsonl(pf), a.limit) if a.job == 'g' else items_n(a.limit)
    arms = [('d', d) for d in (2, 3, 4)] + [(v, x) for v in NEG[a.job] for x in AL[a.job][v]]
    path = lambda v, x: os.path.join(OUT, a.job, a.model, f'{v}_{x}.jsonl')
    todo = [t for t in arms if not out_ok(path(*t), inp, vars(a))]
    log(f'{a.model} {a.job}: {len(I)} items, {len(todo)} of {len(arms)} arms to do')
    if not todo:
        return
    from engine import Engine
    eng = Engine(model_path(a.model), device=a.device, dtype=torch.float32 if a.device == 'cpu' else torch.bfloat16, log=log)
    tok = load_tok(model_path(a.model))
    nl = newline_ids(tok)
    stops = set(STOP_IDS) | set(nl)
    P = [prompt(tok, r, 'real') for r in I]
    log(f'tokens per prompt: mean {sum(map(len, P)) / len(P):.0f} max {max(map(len, P))}')
    for v, x in todo:
        t0 = time.time()
        kw = dict(stop_ids=STOP_IDS, stop_tokens_extra=nl, progress_every=40)
        if v == 'd':
            res = eng.generate(P, A_MAX_NEW, Greedy(x), loops_needed=(x,), n_loops=x, **kw)
        else:
            two = [p for r, real in zip(I, P) for p in (real, prompt(tok, r, v))]
            res = eng.generate(two, A_MAX_NEW, Two(x), loops_needed=(4,), unit=2, **kw)
            assert all(res[k]['ids'] == res[k + 1]['ids'] for k in range(0, len(res), 2))
            res = res[0::2]
        keep = ('id', 'grp', 'prop', 'bin', 'n', 'sw', 'pos', 'gold', 'wrong')
        rows = [{**{k: r[k] for k in keep if k in r}, 'text': tok.decode(strip_stop(g['ids'], stops)), 'finish': g['finish'], 'n_new': g['n_new']} for r, g in zip(I, res)]
        write_jsonl(path(v, x), rows)
        finalize(path(v, x), inp, vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
        log(f'{a.model} {a.job} {v}_{x}: rows={len(rows)} {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
