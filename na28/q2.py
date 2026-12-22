import argparse, os, time
import torch
import exp_a
from common import A_SUFFIX, B_H, B_SHORT_MAX_NEW, B_SUFFIX, B_TOP_P, OUT, STOP_IDS, chat_ids, check_vord, finalize, h, load_tok, model_path, norm_answer, out_ok, read_jsonl, vord_path, write_jsonl
PRE = 'Q: How many days are in a week? A: seven\nQ: What is the capital of Japan? A: Tokyo\nQ: What color is fresh snow? A: white\n'
CELLS = ['c1', 'c3', 'c4', 'c6', 'c9', 'c6a', 'c6b', 'c4a', 'c4b']
REPS = list(range(8, 24))


def two_by_two(eng, tok, qs, log):
    al = {q['qid']: sorted((x for x in q['answers'] if norm_answer(x)), key=lambda x: (len(x), x)) for q in qs}
    ns = {k: {norm_answer(x) for x in v} for k, v in al.items()}
    by = {}
    for q in qs:
        by.setdefault(q['prop'], []).append(q)
    plan, items = [], []
    for q in qs:
        c = [d for d in by[q['prop']] if d['subj_id'] != q['subj_id'] and al[d['qid']] and not (ns[d['qid']] & ns[q['qid']])]
        if not c or not al[q['qid']]:
            continue
        d = min(c, key=lambda d: h('x2', q['qid'], d['qid']))
        a, b = (tok(al[x['qid']][0], add_special_tokens=False)['input_ids'] for x in (q, d))
        P = [chat_ids(tok, x['question'] + ' ' + A_SUFFIX) for x in (q, d)]
        plan.append((q['qid'], d['qid'], al[q['qid']][0], al[d['qid']][0], len(items)))
        items += [(P[0], a), (P[0], b), (P[1], a), (P[1], b)]
    sc = eng.score(items)
    log(f'x2: {len(plan)} of {len(qs)} rows, {len(items)} items')
    return [{'qid': q, 'other': d, 'a': a, 'b': b, 'lp': [sc[k + i]['lp'] for i in range(4)]} for q, d, a, b, k in plan]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--job', required=True, choices=['f', 'p'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--nreps', type=int, default=len(REPS))
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    args, reps = vars(a), REPS[:a.nreps]
    od = os.path.join(OUT, a.job, a.model)
    pf = os.path.join(OUT, 'prompts', 'popqa_dev.jsonl' if a.job == 'f' else 'protoqa_scraped.jsonl')
    qs = read_jsonl(pf)
    names = [f'{v}_{s}' for v in ('v0', 'v1') for s in ('gen', 'x2', 'score')] if a.job == 'f' else CELLS
    path = lambda n: os.path.join(od, n + '.jsonl')
    inp = lambda n: [pf] + ([vord_path(a.model)] if n == 'c3' else []) + ([path(n.replace('score', 'gen'))] if n.endswith('score') else [])
    ok = lambda n: all(os.path.exists(i) for i in inp(n)) and out_ok(path(n), inp(n), args)
    if all(ok(n) for n in names):
        return log(f'{a.model} {a.job}: all valid')
    from engine import Engine
    from pick import make_b
    eng = Engine(model_path(a.model), device=a.device, dtype=torch.float32 if a.device == 'cpu' else torch.bfloat16, log=log)
    tok = load_tok(model_path(a.model))
    vords = torch.from_numpy(check_vord(a.model).astype('int64')) if a.job == 'p' else None
    nl = exp_a.newline_ids(tok)
    for n in names:
        if ok(n):
            continue
        t0, extra = time.time(), {}
        if a.job == 'f':
            v, st = n.split('_')
            Q = [{**q, 'question': (PRE if v == 'v1' else '') + q['question']} for q in qs]
            L = Q[:a.limit] if a.limit else Q
            exp_a._TEXT.clear()
            if st == 'gen':
                rows = exp_a.gen(eng, tok, L, log)
            elif st == 'x2':
                rows = two_by_two(eng, tok, L, log)
            else:
                rows, _ = exp_a.score(eng, tok, L, read_jsonl(path(v + '_gen')), {q['qid']: q for q in Q}, log)
        else:
            L = qs[:a.limit] if a.limit else qs
            P, meta, keys = [], [], []
            for q in L:
                base = chat_ids(tok, q['question'] + ' ' + B_SUFFIX)
                for r in reps:
                    ns = f"q2|{a.model}|{q['qid']}|{n}|{r}"
                    for arm in (0, 1):
                        P.append(base)
                        meta.append({'ns_pair': ns, 'ns_row': f'{ns}|arm{arm}', 'arm': arm})
                        keys.append((q['qid'], r, arm))
            ch = make_b(n, meta, vords=vords, horizon=B_H, top_p=B_TOP_P)
            res = eng.generate(P, B_SHORT_MAX_NEW, ch, loops_needed=ch.loops, stop_ids=STOP_IDS, stop_tokens_extra=nl, unit=2, progress_every=20)
            stops = set(STOP_IDS) | set(nl)
            rows = [{'qid': k[0], 'rep': k[1], 'arm': k[2], 'ids': x['ids'], 'text': tok.decode(exp_a.strip_stop(x['ids'], stops)), 'finish': x['finish'], 'n_new': x['n_new']} for k, x in zip(keys, res)]
            extra = {'sampler_stats': ch.stats}
        write_jsonl(path(n), rows)
        finalize(path(n), inp(n), args, rows=len(rows), sec=round(time.time() - t0, 1), **extra)
        log(f'{a.model} {a.job} {n}: rows={len(rows)} {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
