"""two rewrites of the model's own 4-pass answers by one other model: about half as long, and about as long; both keep every result in order. usage: q15.py --model ouro26 [--limit n]"""
import argparse, json, os, re, time
from common import MODELS, OUT, finalize, h, load_tok, model_path, out_ok, read_jsonl, write_jsonl
from keep import KEEP
N, MINT, RANGE = 8, 80, {'short': (0.25, 0.70), 'same': (0.85, 1.25)}
RULES = ('Rules: keep every calculation and every intermediate result, in the same order and with the same numbers; '
       'do not add, fix, merge or skip any step; {how}; do not use headings. '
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


def good(src, new, q, gold, ntok, kind='short'):
    """reason for refusing the shorter text, '' if it passes"""
    if new.count('Answer:') != 1 or nums(new.split('Answer:')[1])[:1] != nums(gold)[:1] or new.split('Answer:')[1].strip().count('\n'):
        return 'end'
    r = ntok(body(new)) / ntok(body(src))
    lo, hi = RANGE[kind]
    if not lo <= r <= hi:
        return 'long' if r > hi else 'short'
    if not set(nums(new)) <= set(nums(src)) | set(nums(q)) | set(nums(gold)):
        return 'new number'
    if not inside(results(body(src)), results(body(new))):
        return 'lost result'
    return ''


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
    X, why, log = {}, {}, []
    for kind, k, first, how in [(kind, k, *p) for kind, L in ASK.items() for k, p in enumerate(L)]:
        J = [i for i in I if (kind, i) not in X]      # later wordings only for questions without a usable text yet
        C = [[{'role': 'user', 'content': first + RULES.format(how=how, g=gold(i), q=raw[600 + i]['question'], s=body(own[i]['text']))}] for i in J]
        R = m.chat(C, SamplingParams(n=N, temperature=0.7, top_p=0.95, max_tokens=900, seed=0), use_tqdm=False)
        w = why[f'{kind}{k}'] = {}
        for i, r in zip(J, R):
            for t, o in enumerate(r.outputs):
                x = o.text.strip()
                g = good(own[i]['text'], x, raw[600 + i]['question'], gold(i), ntok, kind) or 'ok'
                w[g] = w.get(g, 0) + 1
                if g == 'ok':
                    X.setdefault((kind, i), (body(x), [k, t + 1]))
        log.append({'kind': kind, 'k': k, 'asked': len(J), 'examples': [{'i': i, 'why': good(own[i]['text'], r.outputs[0].text.strip(), raw[600 + i]['question'], gold(i), ntok, kind), 'text': r.outputs[0].text} for i, r in list(zip(J, R))[:20]]})
    rows = [{'i': i, 'gold': gold(i), 'long': body(own[i]['text']), **{k: X[k, i][0] for k in ASK}, 'tries': [X[k, i][1] for k in ASK]} for i in I if all((k, i) in X for k in ASK)]
    write_jsonl(path, rows)
    write_jsonl(path.replace('short', 'rewrites'), log)
    finalize(path, [f, own_f], vars(a), rows=len(rows), sources=len(I), why=why, total=round(time.time() - t0, 1))
    print(f'{a.model}: {len(rows)} of {len(I)} sources (kept {len(KEEP[a.model])}), candidates {why}, passed {({k: sum(q[0] == k for q in X) for k in ASK})}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
