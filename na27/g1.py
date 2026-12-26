"""gradients in bf16 with each attention kernel against full precision with the plain kernel. usage: g1.py <ouro14|ouro26>"""
import gc, os, random, re, sys, time
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend as B, sdpa_kernel
import q6, t21, t23
from common import h, load_tok, model_path
from q5 import load
NAME, NB, MT, LM = sys.argv[1], int(os.environ.get('NB', '6')), int(os.environ.get('MT', '4')), int(os.environ.get('LM', '40'))
KER = {'cudnn': B.CUDNN_ATTENTION, 'efficient': B.EFFICIENT_ATTENTION, 'math': B.MATH}
log = lambda s: print(time.strftime('%H:%M:%S ', time.gmtime()) + s, flush=True)
tok = load_tok(model_path(NAME)); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
raw = [r for _, r in sorted(enumerate(load('gsm')[1]), key=lambda t: h('s4', 'gsm', t[0]))]
sol = lambda r: re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip() + '\nAnswer: ' + r['answer'].split('####')[1].strip().replace(',', '')
tr = [(q6.gsm_prompt(tok, r['question']), enc(sol(r)) + [2]) for r in raw[600:600 + 16 * NB]]
names, words = t21.pools(tok); g = random.Random(5); BT = [t23.batch(g, names, words, 'four', LM) for _ in range(NB)]


def grads(dt, ker):
    net = q6.Net(NAME, 'cuda', dt); out = {}
    par = q6.add_lora(net, 61); net.st.on = (1, 2, 3, 4); torch.manual_seed(0)
    for i, w in enumerate(par):
        if i % 2: w.data.normal_(0, 1e-3)
    def take(P): return torch.cat([w.grad.flatten().double() for w in P]).cpu()
    for k in ker:
        for n in range(NB):
            for w in par: w.grad = None
            with sdpa_kernel([KER[k]]):
                for c in range(0, 16, MT):
                    b = sorted(tr[16 * n:16 * n + 16], key=lambda t: len(t[0]) + len(t[1]))[c:c + MT]; ids, ok, pos = q6.pad([p + a for p, a in b], 'cuda'); w = torch.zeros_like(ok)
                    for j, (p, a) in enumerate(b): w[j, ids.shape[1] - len(a) - 1:-1] = True
                    F.cross_entropy(net.head(net.run(ids, ok, pos, loops=4)[3][w]).float(), ids.roll(-1, 1)[w], reduction='sum').backward()
            out['tune', k, n] = take(par)
    q6.drop_lora(net); f = t21.Map(net.dim, 71, 'cuda')
    f.load_state_dict(torch.load(os.path.join(os.environ['LP_BASE'], 'out', 'r21', 'logs', f'{NAME}_s71.pt'), map_location='cuda'))
    net.m.layers[t21.SITE[NAME]].register_forward_pre_hook(lambda m, x: (f(x[0]),) + x[1:])
    for k in ker:
        for n in range(NB):
            f.A.grad = f.B.grad = None
            with sdpa_kernel([KER[k]]):
                for s, w in BT[n]: F.cross_entropy(t21.last(net, [enc(s)]), torch.tensor([enc(' ' + w)[0]], device='cuda')).backward()
            out['map', k, n] = take([f.A, f.B])
    return out


R = grads(torch.float32, ['math']); gc.collect(); torch.cuda.empty_cache(); log("full precision done")
G = grads(torch.bfloat16, list(KER))
for what in ('tune', 'map'):
    for k in KER:
        e = [((G[what, k, n] - R[what, 'math', n]).norm() / R[what, 'math', n].norm()).item() for n in range(NB)]
        c = [F.cosine_similarity(G[what, k, n], R[what, 'math', n], dim=0).item() for n in range(NB)]
        log(f"{NAME} {what} {k}: relative error median {sorted(e)[NB // 2]:.3f} all {' '.join('%.3f' % x for x in e)} | cosine {' '.join('%.3f' % x for x in c)}")
log('done')
