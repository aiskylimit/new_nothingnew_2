import argparse, glob, os, time
import torch
from common import A_MAX_NEW, A_SUFFIX, BASE, OUT, chat_ids, finalize, h, load_tok, model_path, norm_answer, out_ok, read_jsonl, sha_file, write_jsonl
from exp_a import newline_ids, strip_stop
from common import STOP_IDS
END = 2


def pairs(qs, n):
    by = {}
    for q in qs:
        if q['subj'] in q['question']:
            by.setdefault(q['prop'], []).append(q)
    out = []
    for prop in sorted(by):
        L, used = sorted(by[prop], key=lambda q: h('bind', q['qid'])), set()
        al = {q['qid']: sorted((x for x in q['answers'] if norm_answer(x)), key=lambda x: (len(x), x)) for q in L}
        ns = {k: {norm_answer(x) for x in v} for k, v in al.items()}
        for i, a in enumerate(L):
            if a['qid'] in used or not al[a['qid']]:
                continue
            for b in L[i + 1:]:
                if b['qid'] in used or not al[b['qid']] or b['subj_id'] == a['subj_id'] or ns[a['qid']] & ns[b['qid']]:
                    continue
                used |= {a['qid'], b['qid']}
                out.append((a, b, al[a['qid']][0], al[b['qid']][0]))
                break
    out.sort(key=lambda t: h('bindpair', t[0]['qid'], t[1]['qid']))
    return out[:n]


def text(recs, q):
    r = ''.join(f'Record {i + 1}: {x} {y}\n' for i, (x, y) in enumerate(recs))
    return (r + 'Use only these records. ' if recs else '') + q + ' ' + A_SUFFIX


def job_h(eng, tok, a, log):
    P = pairs(read_jsonl(os.path.join(OUT, 'prompts', 'popqa_dev.jsonl')), a.limit or 512)
    log(f'h: {len(P)} pairs')
    rows, items, gp = [], [], []
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids'] + [END]
    for qa, qb, x, y in P:
        cand = [enc(x), enc(y)]
        Q = [qa['question'], qb['question']]
        M = [q['question'].replace(q['subj'], 'someone') for q in (qa, qb)]
        r = {'a': qa['qid'], 'b': qb['qid'], 'prop': qa['prop'], 'bins': [qa['pop_bin'], qb['pop_bin']], 'ans': [x, y], 'n': [len(c) for c in cand], 'ctx': []}
        ctx = [('none', 0, 0, [])]
        for sw in (0, 1):
            z = [y, x] if sw else [x, y]
            for rev in (0, 1):
                R = [(Q[0], z[0]), (Q[1], z[1])]
                ctx.append(('rec', sw, rev, R[::-1] if rev else R))
        for kind, sw, rev, R in ctx:
            for w in (0, 1):
                for mask in (0, 1):
                    t = chat_ids(tok, text(R, M[w] if mask else Q[w]))
                    c = {'kind': kind, 'sw': sw, 'rev': rev, 'w': w, 'mask': mask, 'k': len(items)}
                    items += [(t, cand[0]), (t, cand[1])]
                    if kind == 'rec' and not mask:
                        c['g'] = len(gp)
                        gp.append(t)
                    r['ctx'].append(c)
        rows.append(r)
    sc = eng.score(items)
    nl = newline_ids(tok)
    stops = set(STOP_IDS) | set(nl)
    from pick import Greedy
    G = {d: eng.generate(gp, A_MAX_NEW, Greedy(d), loops_needed=(d,), stop_ids=STOP_IDS, stop_tokens_extra=nl, n_loops=d) for d in (2, 3, 4)}
    for r in rows:
        for c in r['ctx']:
            k = c.pop('k')
            c['lp'] = [[v * r['n'][i] for v in sc[k + i]['lp']] for i in (0, 1)]
            if 'g' in c:
                g = c.pop('g')
                c['gen'] = {str(d): tok.decode(strip_stop(G[d][g]['ids'], stops)) for d in G}
    return rows


def load_mc(name):
    import pandas as pd
    f = sorted(glob.glob(os.path.join(BASE, 'x', name, '*.parquet')))
    assert len(f) == 1, f
    out = []
    for r in pd.read_parquet(f[0]).to_dict('records'):
        t = [str(x) for x in r['choices']['text']]
        lab = [str(x) for x in r['choices']['label']]
        if len(t) == 4 and str(r['answerKey']) in lab:
            out.append({'id': str(r['id']), 'q': str(r.get('question') or r.get('question_stem')), 'opt': t, 'gold': lab.index(str(r['answerKey']))})
    out.sort(key=lambda r: h('mc23', name, r['id']))
    return out, sha_file(f[0])


def job_o(eng, tok, a, log):
    L = [tok(c, add_special_tokens=False)['input_ids'] for c in 'ABCD']
    assert all(len(x) == 1 for x in L), L
    rows, items = [], []
    for name, n in (('arc', 656), ('obqa', 400)):
        D, sha = load_mc(name)
        n = a.limit or n
        log(f'o: {name} {len(D)} four-choice items, use {n}, file {sha[:12]}')
        for i, d in enumerate(D[:n]):
            part = 'eval' if i < 400 or a.limit else 'calib'
            for rot in range(4):
                o = [d['opt'][(j + rot) % 4] for j in range(4)]
                t = chat_ids(tok, d['q'] + '\n' + '\n'.join(f'{c}. {x}' for c, x in zip('ABCD', o)) + '\nAnswer with the letter only.')
                rows.append({'set': name, 'part': part, 'id': d['id'], 'rot': rot, 'gold': (d['gold'] - rot) % 4, 'k': len(items)})
                items += [(t, x) for x in L]
    sc = eng.score(items)
    for r in rows:
        k = r.pop('k')
        r['lp'] = [sc[k + j]['lp'] for j in range(4)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--job', required=True, choices=['h', 'o'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--nreps', type=int, default=0)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    p = os.path.join(OUT, a.job, a.model + '.jsonl')
    inp = [os.path.join(OUT, 'prompts', 'popqa_dev.jsonl')] if a.job == 'h' else sorted(glob.glob(os.path.join(BASE, 'x', 'arc', '*.parquet')) + glob.glob(os.path.join(BASE, 'x', 'obqa', '*.parquet')))
    if out_ok(p, inp, vars(a)):
        return log(f'{a.model} {a.job}: valid')
    from engine import Engine
    eng = Engine(model_path(a.model), device=a.device, dtype=torch.float32 if a.device == 'cpu' else torch.bfloat16, log=log)
    t0 = time.time()
    rows = {'h': job_h, 'o': job_o}[a.job](eng, load_tok(model_path(a.model)), a, log)
    write_jsonl(p, rows)
    finalize(p, inp, vars(a), rows=len(rows), sec=round(time.time() - t0, 1))
    log(f'{a.model} {a.job}: rows={len(rows)} {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
