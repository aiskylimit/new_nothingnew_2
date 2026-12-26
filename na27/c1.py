"""which way of writing answers is wrong here: file hashes, fixed one-pass scores, then the same questions with different kernels"""
import glob, hashlib, os, re, sys, time, torch
import f1, pandas as pd
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer
def sha(f):
    x = hashlib.sha256()
    with open(f, 'rb') as g:
        for b in iter(lambda: g.read(1 << 24), b''): x.update(b)
    return x.hexdigest()
N, CAP, GB = int(os.environ.get('N', '64')), 200, int(os.environ.get('GBT', '64'))
print(torch.__version__, torch.cuda.get_device_name(), flush=True)
for n in os.environ.get('MODS', 'dense14,dense26').split(','):
    M = os.path.join(f1.BASE, 'models', n)
    for f in sorted(glob.glob(M + '/*')): print(n, os.path.basename(f), os.path.getsize(f), sha(f) if f.endswith(('.safetensors', 'config.json', 'tokenizer.json')) else '', flush=True)
    tok = AutoTokenizer.from_pretrained(M); stop = [tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id]
    raw = pd.read_parquet(glob.glob(f1.BASE + '/x/s_gsm/*.parquet')[0]).to_dict('records'); raw = [r for _, r in sorted(enumerate(raw), key=lambda t: f1.h('s4', 'gsm', t[0]))]
    P = [f1.prompt(tok, r['question']) for r in raw[6000:6000 + N]]
    def load(att, dt=torch.bfloat16):
        m = AutoModelForCausalLM.from_pretrained(M, dtype=dt, attn_implementation=att).cuda().eval(); m.generation_config = type(m.generation_config)(); return m
    def show(name, m, gb, ctx=None):
        t0, box, G = time.time(), {'o': []}, m.generate
        def g(**k): o = G(**k); box['o'].append((k['input_ids'], k['attention_mask'], o)); return o
        m.generate = g; f1.GB = gb
        if ctx:
            with sdpa_kernel(ctx): R = f1.gen(m, tok, P, 1, CAP)
        else: R = f1.gen(m, tok, P, 1, CAP)
        m.generate = G; n = far = 0
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            for ids, ok, o in box['o']:
                for r in range(0, len(o), 4):
                    s = o[r][ok[r].argmax():][None]; p = int(ok[r].sum()); L = m(input_ids=s, use_cache=False).logits[0, p - 1:-1].float(); y = s[0, p:]
                    e = next((i + 1 for i, t in enumerate(y.tolist()) if t in stop), len(y)); gap = (L.max(-1).values - L.gather(1, y[:, None])[:, 0])[:e]; n += e; far += int((gap > .5).sum())
        d = sum(bool(re.search(r'\b([A-Za-z]+) \1\b', t)) for t, _, _ in R); print(f'{n_} {name}: doubled {d}/{len(R)}, tokens not the one-pass choice {far}/{n}, {time.time() - t0:.0f}s', flush=True)
    n_ = n; m = load('sdpa')
    for i in (0, 1):
        for nm, c in (('math', [SDPBackend.MATH]), ('flash', [SDPBackend.FLASH_ATTENTION]), ('any', None)):
            x = torch.tensor([P[i]]).cuda()
            with torch.no_grad():
                if c:
                    with sdpa_kernel(c): L = m(input_ids=x, use_cache=False).logits[0, -1].float()
                else: L = m(input_ids=x, use_cache=False).logits[0, -1].float()
            v, j = L.topk(4); print(n, 'one pass', i, nm, [(tok.decode([a]), round(b, 2)) for a, b in zip(j.tolist(), v.tolist())], round(L.logsumexp(0).item(), 3), flush=True)
    show(f'as run, batch {GB}', m, GB); show('batch 16', m, 16); show('batch 1 x 8' , m, 1) if N <= 8 else None
    show('math kernel', m, GB, [SDPBackend.MATH]); show('memory-efficient kernel', m, GB, [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    del m; torch.cuda.empty_cache(); m = load('eager'); show('eager', m, GB); del m; torch.cuda.empty_cache()
print('done', flush=True)
