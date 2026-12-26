"""greedy answers under four instructions and sampled solutions. usage: v1.py --model <name> [--limit n]"""
import argparse, glob, json, os, re, time
from f1 import BASE, OUT, gold_of, h, log, num, sol_of
ASK = {
    'std': 'Solve step by step. End with "Answer: " and the number.',
    'b1': 'Solve step by step and be brief. End with "Answer: " and the number.',
    'b2': 'Solve in one short line of calculation per step, without any other text. End with "Answer: " and the number.',
    'b3': 'Write only the calculations you need, as short as possible. End with "Answer: " and the number.',
}
PARTS = {'dev': (5000, 5200), 'old': (6000, 6400), 'test': (6400, 6900)}
TRAIN, NS, CAP = (600, 3000), 12, 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    K, S = os.path.join(OUT, 'k', a.model), os.path.join(OUT, 'big', a.model)
    os.makedirs(K, exist_ok=True)
    os.makedirs(S, exist_ok=True)
    f = glob.glob(os.path.join(BASE, 'x', 's_gsm', '*.parquet'))
    assert len(f) == 1, f
    raw = pd.read_parquet(f[0]).to_dict('records')
    raw = [r for _, r in sorted(enumerate(raw), key=lambda t: h('s4', 'gsm', t[0]))]
    M = os.path.join(BASE, 'models', a.model)
    tok = AutoTokenizer.from_pretrained(M)
    P = lambda q, v: {'prompt_token_ids': tok(tok.apply_chat_template([{'role': 'user', 'content': q + '\n' + ASK[v]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids']}
    stop = [tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id]
    m = LLM(M, dtype='bfloat16', max_model_len=2048, gpu_memory_utilization=float(os.environ.get('LP_VMEM', '0.2')), enforce_eager=True, generation_config='vllm', seed=0, attention_backend='FLASH_ATTN', enable_prefix_caching=True)

    def run(name, jobs, sp):
        t0 = time.time()
        R = m.generate([P(raw[i]['question'], v) for i, v in jobs], sp, use_tqdm=False)
        rows = [{'i': i, 'v': v, 'gold': gold_of(raw[i]), 'text': tok.decode([t for t in o.token_ids if t not in stop], skip_special_tokens=True), 'n': len(o.token_ids), 'finish': o.finish_reason, **({'p': r.prompt_token_ids, 'y': list(o.token_ids)} if name == 'greedy' else {})} for (i, v), r in zip(jobs, R) for o in r.outputs]
        for x in rows:
            x['ok'] = x['finish'] == 'stop' and num(x['text']) == float(x['gold'])
        n = sum(x['n'] for x in rows)
        log(f'{name}: {len(rows)} answers, {n} tokens, {time.time() - t0:.0f}s, {n / (time.time() - t0):.0f} tok/s')
        return rows
    cut = lambda lo, hi: range(lo, lo + a.limit if a.limit else hi)
    if not os.path.exists(os.path.join(K, 'greedy.jsonl')):
        R = run('greedy', [(i, v) for q in PARTS.values() for i in cut(*q) for v in ASK], SamplingParams(temperature=0, max_tokens=CAP, repetition_penalty=1.0, stop_token_ids=stop))
        for p, (lo, hi) in PARTS.items():
            for v in ASK:
                x = [r for r in R if lo <= r['i'] < hi and r['v'] == v]
                log(f"greedy {p} {v}: right {100 * sum(r['ok'] for r in x) / len(x):.1f}% tokens {sum(r['n'] for r in x) / len(x):.0f} cap {sum(r['finish'] != 'stop' for r in x)}")
        write(os.path.join(K, 'greedy.jsonl'), R)
    if not os.path.exists(os.path.join(K, 'pairs.jsonl')):
        jobs = [(i, v) for i in cut(*TRAIN) for v in ASK]
        R = run('sampled', jobs, SamplingParams(n=NS, temperature=0.8, top_p=1.0, max_tokens=CAP, repetition_penalty=1.0, stop_token_ids=stop, seed=1))
        write(os.path.join(S, 'sampled.jsonl'), R)
        by = {}
        for r in R:
            by.setdefault((r['i'], r['v']), []).append(r)
        for v in ASK:
            x = [r for r in R if r['v'] == v]
            log(f"sampled {v}: right {100 * sum(r['ok'] for r in x) / len(x):.1f}% tokens {sum(r['n'] for r in x) / len(x):.0f}")
        out = []
        for i in cut(*TRAIN):
            g, best = len(tok(sol_of(raw[i]), add_special_tokens=False)['input_ids']) + 1, None
            for v in ASK:
                ok = [r for r in by[(i, v)] if r['ok']]
                s = [r for r in ok if abs(r['n'] - g) <= 0.2 * g]
                if not s:
                    continue
                s = min(s, key=lambda r: (abs(r['n'] - g), h('s', i, v, r['text'])))
                l = [r for r in ok if r['n'] >= 1.5 * s['n']]
                if l:
                    l = min(l, key=lambda r: (abs(r['n'] - 2.4 * g), h('l', i, v, r['text'])))
                    c = (h('v', i, v), v, s, l)
                    best = c if best is None or c[0] < best[0] else best
            if best:
                out.append({'i': i, 'given': g, 'v': best[1], 'short': best[2]['text'], 'ns': best[2]['n'], 'long': best[3]['text'], 'nl': best[3]['n']})
        write(os.path.join(K, 'pairs.jsonl'), out)
        z = max(1, len(out))
        log(f"pairs {len(out)} of {len(cut(*TRAIN))}: given {sum(r['given'] for r in out) / z:.0f} short {sum(r['ns'] for r in out) / z:.0f} long {sum(r['nl'] for r in out) / z:.0f} by instruction {({v: sum(r['v'] == v for r in out) for v in ASK})}")
    log('all done')


def write(p, rows):
    with open(p + '.tmp', 'w') as g:
        g.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    os.replace(p + '.tmp', p)


if __name__ == '__main__':
    main()
