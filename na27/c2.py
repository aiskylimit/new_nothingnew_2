"""do the default attention choices of this machine give the same result as the plain math kernel? usage: c2.py <dense14|ouro14|ouro26|d4>"""
import os, re, sys, time, glob, json, random
import torch
import torch.nn.functional as F
import pandas as pd
from torch.nn.attention import SDPBackend as B, sdpa_kernel
NAME, N, CAP = sys.argv[1], int(os.environ.get('N', '64')), int(os.environ.get('CAP', '200'))
MT = int(os.environ.get('MT', '4'))
KER = {'default': None, 'flash': [B.FLASH_ATTENTION, B.MATH], 'cudnn': [B.CUDNN_ATTENTION, B.MATH], 'efficient': [B.EFFICIENT_ATTENTION, B.MATH], 'math': [B.MATH]}
IDS = {0: 'math', 1: 'flash', 2: 'efficient', 3: 'cudnn'}
class Ctx:
    def __init__(self, k): self.c = sdpa_kernel(KER[k]) if KER[k] else None
    def __enter__(self): self.c and self.c.__enter__()
    def __exit__(self, *a): self.c and self.c.__exit__(*a)
log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)
dup = lambda T: sum(bool(re.search(r'\b([A-Za-z]+) \1\b', t)) for t in T)
q = torch.randn(4, 16, 9, 128, dtype=torch.bfloat16, device='cuda')
m1 = torch.ones(4, 1, 1, 9, dtype=torch.bool, device='cuda'); m1[0, ..., :3] = False
if NAME != 'd4':
    pick = lambda *a, **k: IDS.get(int(torch._fused_sdp_choice(*a, **k)), '?')
    log(f"{torch.__version__} {torch.cuda.get_device_name()} chosen: full+mask {pick(q, q, q, m1.expand(4, 1, 9, 9))} full causal {pick(q, q, q, None, 0.0, True)} one token+mask {pick(q[:, :, :1], q, q, m1)} one token no mask {pick(q[:, :, :1], q, q)}")
def count(one, X):
    n = bad = 0
    with torch.no_grad(), sdpa_kernel(B.MATH):
        for p, y in X:
            L = one(p + y)[len(p) - 1:-1].float(); n += len(y); bad += int((L.max(-1).values - L.gather(1, torch.tensor(y, device='cuda')[:, None])[:, 0] > .5).sum())
    return f'off {bad}/{n}'
if NAME in ('dense14', 'd4'):
    import f1, d1
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.enable_flash_sdp(True); torch.backends.cuda.enable_cudnn_sdp(True)
    M = os.path.join(f1.BASE, 'models', NAME); tok = AutoTokenizer.from_pretrained(M)
    raw = pd.read_parquet(glob.glob(f1.BASE + '/x/s_gsm/*.parquet')[0]).to_dict('records'); raw = [r for _, r in sorted(enumerate(raw), key=lambda t: f1.h('s4', 'gsm', t[0]))][6000:6000 + N]
    m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).cuda().eval(); log(f'{NAME} attention: {m.config._attn_implementation}')
    if NAME == 'dense14': m.generation_config = type(m.generation_config)()
    mod, G = (f1 if NAME == 'dense14' else d1), m.generate; P = [mod.prompt(tok, r['question']) for r in raw]
    for k in (('default', 'flash', 'cudnn') if NAME == 'dense14' else ('default', 'efficient')):
        for n in ((1,) if NAME == 'dense14' else (1, 2, 4)):
            box = []
            def g(**a): o = G(**a); box.append((a['attention_mask'], o)); return o
            m.generate = g; t0 = time.time()
            try:
                with Ctx(k): R = mod.gen(m, tok, P, n, CAP)
            except RuntimeError as e: log(f'{NAME} {k} {n}: {str(e)[:150]}'); continue
            X = []
            for ok, o in box:
                for a, r in zip(ok, o): s = int((1 - a).sum()); p = r[s:len(a)].tolist(); y = r[len(a):].tolist(); e = next((i + 1 for i, t in enumerate(y) if t in (tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id)), len(y)); X.append((p, y[:e]))
            log(f'{NAME} loops {n} {k}: doubled {dup(t for t, _, _ in R)}/{N} ' + count(lambda s: m(input_ids=torch.tensor([s], device="cuda"), use_cache=False).logits[0], X) + f' {time.time() - t0:.0f}s')
else:
    import q6, q11, t21, t23
    from common import h, load_tok, model_path
    from q5 import load
    net, tok = q6.Net(NAME, 'cuda', torch.bfloat16), load_tok(model_path(NAME)); net.tokens = 12000
    raw = [r for _, r in sorted(enumerate(load('gsm')[1]), key=lambda t: h('s4', 'gsm', t[0]))]
    P = [q6.gsm_prompt(tok, r['question']) for r in raw[6000:6000 + N]]
    for k in ('default', 'efficient'):
        for d in (4, 2):
            t0 = time.time()
            with Ctx(k): R, _ = q11.gen(net, P, d, CAP, 8.0)
            X = [(p, r['ids']) for p, r in zip(P, R)]
            log(f"{NAME} loops {d} {k}: doubled {dup(tok.decode(r['ids']) for r in R)}/{N} " + count(lambda s: net.head(net.run(*q6.pad([s], 'cuda'), loops=d)[d - 1][0]), X) + f' {time.time() - t0:.0f}s')
    sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + r['answer'].split('####')[1].strip().replace(',', '')
    tr = [(q6.gsm_prompt(tok, r['question']), tok(sol(r), add_special_tokens=False)['input_ids'] + [2]) for r in raw[600:616]]
    par = q6.add_lora(net, 61); net.st.on = 'full'; torch.manual_seed(0)
    for i, w in enumerate(par):
        if i % 2: w.data.normal_(0, 1e-3)
    def grad(par, f):
        for w in par: w.grad = None
        f(); return torch.cat([w.grad.flatten().double() for w in par])
    def tune():
        for c in range(0, 16, MT):
            b = tr[c:c + MT]; ids, ok, pos = q6.pad([p + a for p, a in b], 'cuda'); w = torch.zeros_like(ok)
            for j, (p, a) in enumerate(b): w[j, ids.shape[1] - len(a) - 1:-1] = True
            F.cross_entropy(net.head(net.run(ids, ok, pos, loops=4)[3][w]).float(), ids.roll(-1, 1)[w], reduction='sum').backward()
    V = {}
    for k in ('math', 'default', 'efficient'):
        with Ctx(k): V[k] = grad(par, tune)
    cos = lambda a, b: f'cos {F.cosine_similarity(a, b, dim=0).item():.4f} size {(a.norm() / b.norm()).item():.4f}'
    log(f"{NAME} tuning gradient against math: default {cos(V['default'], V['math'])}, efficient {cos(V['efficient'], V['math'])}")
    q6.drop_lora(net); net.st.on = ()
    names, words = t21.pools(tok); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    f = t21.Map(net.dim, 71, 'cuda'); q = os.path.join(os.environ['LP_BASE'], 'out', 'r21', 'logs', f'{NAME}_s71.pt'); f.load_state_dict(torch.load(q, map_location='cuda'))
    net.m.layers[t21.SITE[NAME]].register_forward_pre_hook(lambda m, x: (f(x[0]),) + x[1:])
    T = [t for t in t23.tests(names, words, 300, (48, 64, 96)) if t[0]['v'] == 'flat' and t[0]['k'] in (0, 3) and t[0]['d'] < 96 and t[0]['i'] < int(os.environ.get('NP', '40'))]; Q = [enc(s) for _, s in T]; O = {}
    for k in ('default', 'efficient', 'math'):
        with torch.no_grad(), Ctx(k): O[k] = torch.cat([t21.last(net, Q[i:i + 2 * MT])[torch.arange(len(Q[i:i + 2 * MT]))[:, None], torch.tensor([[enc(' ' + w)[0] for w in t[0]['opt']] for t in T[i:i + 2 * MT]])].cpu() for i in range(0, len(Q), 2 * MT)])
    g = torch.tensor([t[0]['t'] for t in T])
    for k in O: log(f"{NAME} programs {k}: right {(O[k].argmax(1) == g).float().mean():.3f} other choice than math {int((O[k].argmax(1) != O['math'].argmax(1)).sum())}/{len(T)} largest score difference {(O[k] - O['math']).abs().max():.2f} mean {(O[k] - O['math']).abs().mean():.3f}")
    G = random.Random(71); BT = t23.batch(G, names, words, 'four', int(os.environ.get('LM', '40'))); V = {}
    def chain():
        for s, w in BT: F.cross_entropy(t21.last(net, [enc(s)]), torch.tensor([enc(' ' + w)[0]], device='cuda')).backward()
    for k in ('math', 'default', 'efficient'):
        with Ctx(k): V[k] = grad([f.A, f.B], chain)
    log(f"{NAME} map gradient against math: default {cos(V['default'], V['math'])}, efficient {cos(V['efficient'], V['math'])}")
log('done')
