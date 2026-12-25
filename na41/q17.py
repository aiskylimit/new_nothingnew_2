"""two rewrites of the model's own 4-pass answers by one other model (short, same length), stricter filter, then a completeness check. usage: q17.py --model ouro26 [--limit n]"""
import argparse, hashlib, json, os, re, time
from common import MODELS, OUT, finalize, h, load_tok, model_path, out_ok, read_jsonl, write_jsonl
from keep import KEEP
N, MINT, TOP, RANGE = 12, 80, 4, {'short': (0.25, 0.70), 'same': (0.85, 1.25)}
RULES = ('Rules: keep every calculation and every intermediate result, in the same order and with the same numbers; '
       'do not add, fix, merge or skip any step; show where every number that is not in the question comes from, also counts and unit conversions '
       '(for example "30 minutes = 0.5 hours" or "3 + 1 + 1 = 5 rooms"); {how}; do not use headings. '
       'End with the line "Answer: {g}".\n\nQuestion:\n{q}\n\nSolution:\n{s}')
ASK = {'short': [('Rewrite the solution so that it has about 60% of its length. ', 'write one short sentence with its calculation for every step; remove introductions and repeated sentences'),
                 ('Shorten the solution by about one third. ', 'keep a few words of explanation for every step; remove repeated sentences'),
                 ('Rewrite the solution so that it is about half as long. ', 'remove introductions, repeated sentences and explanations; write each calculation as a short line')],
       'same': [('Rewrite the solution in your own words at about the same length. ', 'keep the introductions and explanations, but reword them')]}


def nums(t):
    return [x.replace(',', '').rstrip('.') for x in re.findall(r'\d[\d,]*\.?\d*', t)]


def results(t):
    """numbers that directly follow an equals sign, in order"""
    return [x.replace(',', '').rstrip('.') for x in re.findall(r'=\s*\**\\?\$?\s*(\d[\d,]*\.?\d*)', t)]


def inside(a, b):
    """a is a subsequence of b"""
    it = iter(b)
    return all(x in it for x in a)


def body(t):
    return t.split('Answer:')[0].rstrip()


def usable(t, n):
    return n >= MINT and len(results(body(t))) >= 2


WORDS = {w: str(i) for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split())}
WORDS.update(half='2', halves='2', twice='2', double='2', triple='3', thrice='3', dozen='12', quarter='4', third='3', fourth='4', fifth='5', once='1', single='1')


def marks(t):
    """without list markers"""
    return re.sub(r'(?m)^\s*(?:\(?\d+[.)]|[Ss]tep \d+[:.]?)\s+', '', t)


def vals(t):
    return {float(x) for x in nums(marks(t))}


def given(q):
    """numbers of the question, as digits or words"""
    return vals(q) | {float(v) for w, v in WORDS.items() if re.search(r'\b' + w + r's?\b', q.lower())}


def underived(t, q):
    """numbers used before they are given or computed"""
    known, bad, t = given(q) | {1.0, 100.0}, [], marks(t)
    for m in re.finditer(r'\d[\d,]*\.?\d*', t):
        v = float(nums(m[0])[0])
        if re.search(r'=\s*\**\\?\$?\s*$', t[:m.start()]):
            known.add(v)
        elif v not in known:
            bad.append(v)
    return bad


def good(src, new, q, gold, ntok, kind='short'):
    """reason for refusing the text, '' if it passes"""
    if new.count('Answer:') != 1 or nums(new.split('Answer:')[1])[:1] != nums(gold)[:1] or new.split('Answer:')[1].strip().count('\n'):
        return 'end'
    s, x = body(src), body(new)
    lo, hi = RANGE[kind]
    r = ntok(x) / ntok(s)
    if not lo <= r <= hi:
        return 'long' if r > hi else 'short'
    if not vals(x) <= vals(s) | given(q) | given(s) | {1.0, 100.0, float(nums(gold)[0])}:
        return 'new number'
    if not inside(results(s), results(x)):
        return 'lost result'
    if not vals(s) <= vals(x):
        return 'lost number'
    if kind == 'short' and underived(x, q):
        return 'underived'
    return ''


CHECK = ['Question:\n{q}\n\nSolution A:\n{s}\n\nSolution B:\n{x}\n\nB is a rewrite of A. For every number in B that is not in the question, does B show where it comes from (a calculation, a count or a conversion)? '
         'Is every calculation, count, conversion and relation that A uses also in B, in words or symbols? Introductions, plans, repeats and units do not matter. '
         'Go through the steps of A one by one, very briefly. Then end with exactly one line: "Verdict: complete" or "Verdict: incomplete".',
         'You check whether a rewrite lost any reasoning.\n\nQuestion:\n{q}\n\nOriginal:\n{s}\n\nRewrite:\n{x}\n\nList every step of the original whose reason or operands are missing from the rewrite (a result printed without the calculation, count or conversion behind it is missing), or a value that is wrong. '
         'Ignore wording, introductions, repeats and units. If nothing is missing, write "none". End with exactly one line: "Verdict: complete" or "Verdict: incomplete".']


def verdict(t):
    v = re.findall(r'verdict:\W*(complete|incomplete)', t.lower())
    return bool(v) and v[-1] == 'complete'


def check(m, SP, T):
    """T: (question, source, text) -> True if both prompts call it complete"""
    R = m.chat([[{'role': 'user', 'content': c.format(q=q, s=s, x=x)}] for q, s, x in T for c in CHECK], SP, use_tqdm=False)
    v = [verdict(r.outputs[0].text) for r in R]
    return [all(v[i:i + 2]) for i in range(0, len(v), 2)], [r.outputs[0].text for r in R]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from q5 import load
    from vllm import LLM, SamplingParams
    f, raw = load('gsm')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    own_f, path = os.path.join(OUT, 'own', a.model + '.jsonl'), os.path.join(OUT, 'k', a.model, 'short.jsonl')
    if out_ok(path, [f, own_f], vars(a)):
        return
    own, tok, t0 = {r['i']: r for r in read_jsonl(own_f)}, load_tok(model_path(a.model)), time.time()
    ntok = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])
    I = [i for i in KEEP[a.model] if usable(own[i]['text'], own[i]['n'])]
    I = I[:a.limit] if a.limit else I
    gold = lambda i: raw[600 + i]['answer'].split('####')[1].strip().replace(',', '')
    assert all(own[i]['gold'] == gold(i) for i in I)
    m = LLM(model=os.path.join(MODELS, 'q14'), seed=0, gpu_memory_utilization=0.42, max_model_len=4096, enforce_eager=True, attention_backend='FLASH_ATTN', kv_cache_memory_bytes=24 * 2 ** 30)
    greedy = SamplingParams(temperature=0, max_tokens=700)
    X, why, log = {}, {}, []
    for kind, k, first, how in [(kind, k, *p) for kind, L in ASK.items() for k, p in enumerate(L)]:
        J = [i for i in I if (kind, i) not in X]      # later wordings only for questions without a usable text yet
        C = [[{'role': 'user', 'content': first + RULES.format(how=how, g=gold(i), q=raw[600 + i]['question'], s=body(own[i]['text']))}] for i in J]
        R = m.chat(C, SamplingParams(n=N, temperature=0.7, top_p=0.95, max_tokens=900, seed=0), use_tqdm=False)
        w, S = {}, []
        why[f'{kind}{k}'] = w
        mid = sum(RANGE[kind]) / 2
        for i, r in zip(J, R):
            c, s = [], body(own[i]['text'])
            for t, o in enumerate(r.outputs):
                x = o.text.strip()
                g = good(own[i]['text'], x, raw[600 + i]['question'], gold(i), ntok, kind) or 'ok'
                w[g] = w.get(g, 0) + 1
                if g == 'ok' and body(x) not in [b for _, _, b in c]:
                    c.append((abs(ntok(body(x)) / ntok(s) - mid), t, body(x)))
            S += [(i, t, x) for _, t, x in sorted(c)[:TOP]]
        V, _ = check(m, greedy, [(raw[600 + i]['question'], body(own[i]['text']), x) for i, _, x in S])
        w['checked'], w['complete'] = len(S), sum(V)
        for (i, t, x), v in zip(S, V):
            if v:
                X.setdefault((kind, i), (x, [k, t + 1]))
        log.append({'kind': kind, 'k': k, 'asked': len(J), 'examples': [{'i': i, 'complete': v, 'text': x} for (i, _, x), v in list(zip(S, V))[:20]]})
        print(f'{a.model} {kind}{k}: asked {len(J)} {w} have {sum(q[0] == kind for q in X)} {time.time() - t0:.0f}s', flush=True)
    # the same check on texts that a reader has already labelled
    cal, old = {}, os.path.join(OUT, '..', 'r13', 'k', a.model, 'short.jsonl')
    if os.path.exists(old):
        O = sorted(read_jsonl(old), key=lambda r: hashlib.sha256(f"blind13|{a.model}|{r['i']}".encode()).hexdigest())[:50]
        for kind in ASK:
            V, tx = check(m, greedy, [(raw[600 + r['i']]['question'], r['long'], r[kind]) for r in O])
            cal[kind] = {'refused_pairs': [n for n, v in enumerate(V, 1) if not v]}
            write_jsonl(path.replace('short', 'cal_' + kind), [{'n': 1 + j // 2, 'p': j % 2, 'text': t} for j, t in enumerate(tx)])
    rows = [{'i': i, 'gold': gold(i), 'long': body(own[i]['text']), **{k: X[k, i][0] for k in ASK}, 'tries': [X[k, i][1] for k in ASK]} for i in I if all((k, i) in X for k in ASK)]
    write_jsonl(path, rows)
    write_jsonl(path.replace('short', 'rewrites'), log)
    ratio = {k: round(sorted(ntok(r[k]) / ntok(r['long']) for r in rows)[len(rows) // 2], 3) if rows else None for k in ASK}
    finalize(path, [f, own_f], vars(a), rows=len(rows), sources=len(I), why=why, cal=cal, median_ratio=ratio, total=round(time.time() - t0, 1))
    print(f'{a.model}: {len(rows)} of {len(I)} sources (kept {len(KEEP[a.model])}), ratio {ratio}, check on labelled texts {cal}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
