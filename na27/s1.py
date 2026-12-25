"""sample many own answers per question, keep the shortest and the longest usable one. usage: s1.py --model ouro26 [--limit n]"""
import argparse, glob, hashlib, json, os, re, time
BASE, OUT = os.environ['LP_BASE'], os.environ['LP_OUT']
N, TEMP, TOPP, MAXT, MINT, MINU, RATIO, STOP = 32, 0.8, 0.95, 800, 40, 4, 0.6, [0, 2]
OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a / b if b else float('nan')}


def h(*k):
    return hashlib.sha256('|'.join(map(str, k)).encode()).hexdigest()


def num(t):
    t = t.replace('\\!', '')
    b = re.findall(r'\\boxed\{([^{}]*)\}', t)
    src, k = (t.split('Answer:')[-1], 0) if 'Answer:' in t else (b[-1], 0) if b else (t, -1)
    x = re.findall(r'-?\d[\d,]*\.?\d*', src)
    v = x[k].replace(',', '').rstrip('.') if x else None
    return float(v) if v else None


def results(t):
    return re.findall(r'=\s*\**\\?\$?\s*(\d[\d,]*\.?\d*)', t)


def false_calc(t):
    """a op b = c, alone on both sides, that is off by more than rounding"""
    t = re.sub(r'\\text\{[^{}]*\}', ' ', t)
    t = t.replace('\\times', '*').replace('×', '*').replace('\\cdot', '*').replace('\\div', '/').replace('÷', '/').replace('−', '-').replace('\\$', '').replace('$', '').replace('\\,', '').replace('{,}', ',')
    t = re.sub(r'(?<=\d)\s*x\s*(?=\d)', ' * ', t)
    n = r'(\d[\d,]*(?:\.\d+)?)'
    for m in re.finditer(r'(?<![\d.,+\-*/(^%)])(?<![+\-*/(^)]\s)' + n + r'\s*([+\-*/])\s*' + n + r'\s*=\s*' + n + r'(?!\s*[%+\-*/\d^(])', t):
        a, o, b, c = float(m[1].replace(',', '')), m[2], float(m[3].replace(',', '')), float(m[4].replace(',', ''))
        v = OPS[o](a, b)
        if not abs(v - c) <= max(0.011, 0.006 * abs(v)):
            return True
    return False


def why(t, n, stopped, gold):
    if not stopped:
        return 'cut'
    if num(t) != float(gold):
        return 'wrong'
    if n < MINT or len(results(t)) < 2:
        return 'no steps'
    return 'false calc' if false_calc(t) else ''


def pick(S, gold):
    """S: (text, tokens, stopped) -> (short, long, usable, reasons)"""
    R = [why(t, n, s, gold) for t, n, s in S]
    U = sorted((n, h(t), t) for (t, n, _), r in zip(S, R) if not r)
    if len(U) < MINU or U[0][0] > RATIO * U[-1][0]:
        return None, None, len(U), R
    return U[0], U[-1], len(U), R


def save(p, rows):
    with open(p + '.tmp', 'w') as g:
        g.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    os.replace(p + '.tmp', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    import pandas as pd
    from transformers import AutoTokenizer
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'      # the model below is registered in this process only
    from vllm import LLM, ModelRegistry, SamplingParams
    ModelRegistry.register_model('OuroForCausalLM', 'ouro_m:OuroForCausalLM')
    d = os.path.join(OUT, 'k', a.model)
    if os.path.exists(os.path.join(d, 'pairs.jsonl')):
        return
    os.makedirs(d, exist_ok=True)
    raw = pd.read_parquet(glob.glob(os.path.join(BASE, 'x', 's_gsm', '*.parquet'))[0]).to_dict('records')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    gold = lambda i: raw[600 + i]['answer'].split('####')[1].strip().replace(',', '')
    p = os.path.join(BASE, 'models', a.model)
    tok = AutoTokenizer.from_pretrained(p)

    def ids(i):
        s = tok.apply_chat_template([{'role': 'user', 'content': raw[600 + i]['question'] + '\nSolve step by step. End with "Answer: " and the number.'}], add_generation_prompt=True, tokenize=False)
        return {'prompt_token_ids': tok(s, add_special_tokens=False)['input_ids']}
    m = LLM(model=p, trust_remote_code=True, dtype='bfloat16', seed=0, gpu_memory_utilization=0.85, max_model_len=2048, max_num_seqs=1024, enforce_eager=True, attention_backend='FLASH_ATTN')
    own = {r['i']: r for r in map(json.loads, open(os.path.join(BASE, 'out', 'r7', 'g', a.model, 'own.jsonl')))}
    J = sorted(own)[:a.limit or 200]
    assert all(own[i]['gold'] == gold(i) for i in J)
    t0 = time.time()
    G = [o.outputs[0] for o in m.generate([ids(i) for i in J], SamplingParams(temperature=0, max_tokens=512, stop_token_ids=STOP), use_tqdm=False)]
    enc = lambda t: tok(t, add_special_tokens=False)['input_ids'][:16]
    same = sum(enc(g.text) == enc(own[i]['text']) for i, g in zip(J, G)) / len(J)
    acc = [sum(num(t) == float(gold(i)) for i, t in L) / len(J) for L in ([(i, g.text) for i, g in zip(J, G)], [(i, own[i]['text']) for i in J])]
    save(os.path.join(d, 'greedy.jsonl'), [{'i': i, 'text': g.text, 'ref': own[i]['text']} for i, g in zip(J, G)])
    print(f'sampler check: same start {same:.3f}, right {acc[0]:.3f} against {acc[1]:.3f}, {time.time() - t0:.0f}s', flush=True)
    if not a.limit and (same < 0.7 or abs(acc[0] - acc[1]) > 0.1):
        raise SystemExit('sampler check failed')
    I, t0, rows, tot, cnt = list(range(a.limit or 1600)), time.time(), [], 0, {}
    R = m.generate([ids(i) for i in I], SamplingParams(n=N, temperature=TEMP, top_p=TOPP, max_tokens=MAXT, stop_token_ids=STOP, seed=17), use_tqdm=False)
    allr = []
    for i, r in zip(I, R):
        S = [(o.text.strip(), len(o.token_ids), o.finish_reason == 'stop') for o in r.outputs]
        tot += sum(n for _, n, _ in S)
        s, l, u, w = pick(S, gold(i))
        for x in w:
            cnt[x or 'usable'] = cnt.get(x or 'usable', 0) + 1
        allr.append({'i': i, 'gold': gold(i), 'usable': u, 's': [[t, n, x] for (t, n, _), x in zip(S, w)]})
        if s:
            rows.append({'i': i, 'gold': gold(i), 'question': raw[600 + i]['question'], 'short': s[2], 'long': l[2], 'n_short': s[0], 'n_long': l[0], 'usable': u})
    save(os.path.join(d, 'samples.jsonl'), allr)
    save(os.path.join(d, 'pairs.jsonl'), rows)
    med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2] if rows else 0
    print(f"{a.model}: pairs {len(rows)} of {len(I)}, median tokens short {med('n_short')} long {med('n_long')}, samples {cnt}, {tot} tokens, {tot / (time.time() - t0):.0f} tokens/s", flush=True)


if __name__ == '__main__':
    main()
