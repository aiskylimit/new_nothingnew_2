import glob, json, os, sys, time
import torch
import h1
from h1 import DEV, NAMES, log

class Side:

    def __init__(self, l):
        object.__setattr__(self, 'l', l)

    def __getattr__(self, n):
        return getattr(self.l.self_attn if n in NAMES[:4] else self.l.mlp, n)

    def __setattr__(self, n, v):
        setattr(self.l.self_attn if n in NAMES[:4] else self.l.mlp, n, v)

class Given:
    n_loops = 4

    def __init__(self, path, dtype, device):
        import transformers.modeling_rope_utils as ro
        from transformers import AutoConfig
        if 'default' not in ro.ROPE_INIT_FUNCTIONS:

            def plain(config, device=None, seq_len=None, **k):
                d = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
                b = getattr(config, 'rope_theta', None) or config.rope_parameters['rope_theta']
                return (1.0 / b ** (torch.arange(0, d, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / d), 1.0)
            ro.ROPE_INIT_FUNCTIONS['default'] = plain
        c = AutoConfig.from_pretrained(path, trust_remote_code=True)
        c.total_ut_steps = 4
        for k in ('early_exit_step', 'early_exit_threshold'):
            setattr(c, k, None)
        if not hasattr(c, 'pad_token_id'):
            c.pad_token_id = None
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        C = get_class_from_dynamic_module(c.auto_map['AutoModelForCausalLM'], path)
        R = sys.modules[C.__module__].OuroRotaryEmbedding
        if not hasattr(R, 'compute_default_rope_parameters'):
            R.compute_default_rope_parameters = staticmethod(lambda config=None, device=None, seq_len=None, **k: ro.ROPE_INIT_FUNCTIONS['default'](config, device, seq_len))
        self.f = C.from_pretrained(path, config=c, dtype=dtype, attn_implementation='sdpa').to(device).eval()
        self.f.model.total_ut_steps = 4
        self.layers, self.lm_head, self.embed_tokens = ([Side(l) for l in self.f.model.layers], self.f.lm_head, self.f.model.embed_tokens)
        self.now = {}
        for l in self.f.model.layers:
            l.register_forward_pre_hook(self.hook, with_kwargs=True)

    def hook(self, mod, args, kw):
        g = self.now.get('gates')
        self.now['ctx']['g'] = None if g is None else g[int(kw['current_ut'])]

    @classmethod
    def load(cls, path, dtype=torch.bfloat16, device='cpu', n_loops=4):
        assert n_loops == 4
        return cls(path, dtype, device)

    def requires_grad_(self, on):
        self.f.requires_grad_(on)

    def modules(self):
        return self.f.modules()

def fwd(m, ids, ctx, gates=None):
    m.now.update(ctx=ctx, gates=gates)
    x = m.f.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)[1]
    ctx['g'] = None
    assert len(x) == 4
    return x

@torch.no_grad()
def look():
    import v
    tok, E, P, _ = v.questions()
    ex = torch.load(os.path.join(h1.OUT, 'big', f'train_{v.LIM}.pt'), weights_only=False)[0]
    own = h1.Core.load(v.MD, dtype=torch.bfloat16 if DEV != 'cpu' else torch.float32, device=DEV, n_loops=4)
    ref = Given.load(v.MD, torch.bfloat16 if DEV != 'cpu' else torch.float32, DEV)
    out = {}
    for n in os.environ['LP_LOOK'].split():
        S = torch.load(os.path.join(v.SRC, 'big/ouro14', n + '.pt'), weights_only=False)[0]
        for m in (own, ref):
            if not hasattr(m, 'par'):
                m.ctx, m.par = h1.add(m, 0)
            [p.copy_(s) for p, s in zip(m.par, S, strict=True)]
        a = b = t = 0.0
        for i, k in ex[-96:]:
            ids = torch.tensor([i], device=DEV)
            for q, (m, g) in enumerate(((own, FWD), (ref, fwd))):
                l = float(torch.nn.functional.cross_entropy(m.lm_head(g(m, ids, m.ctx)[-1][0, k - 1:-1]).float(), ids[0, k:], reduction='sum'))
                a, b = (a + l * (q == 0), b + l * (q == 1))
            t += len(i) - k
        out[n] = {'loss_own': round(a / t, 5), 'loss_given': round(b / t, 5)}
        for s in os.environ.get('LP_SETS', 'm500 gsm').split():
            f = [x for d in os.environ['LP_RAW'].split(':') for x in glob.glob(f'{d}/{n}_{s}_4.json')]
            R, t0, c = (json.load(open(f[0])), time.time(), [0, 0, 0, 0])
            for p, y in zip(P[s], R):
                L = ref.lm_head(fwd(ref, torch.tensor([p + y], device=DEV), ref.ctx)[-1][0, len(p) - 1:-1]).float()
                gap = L.max(-1).values - L.gather(1, torch.tensor(y, device=DEV)[:, None])[:, 0]
                bad = int((gap > 0.5).sum())
                c = [c[0] + len(y), c[1] + int((gap > 0).sum()), c[2] + bad, c[3] + (bad > 0)]
            out[n][s] = dict(zip(('tokens', 'not_top', 'more_than_half_below', 'answers_with_such'), c))
            log(f'{n} {s}: {out[n][s]} {time.time() - t0:.0f}s')
        log(f"{n}: loss {out[n]['loss_own']} own, {out[n]['loss_given']} given")
    json.dump(out, open(os.path.join(h1.OUT, 'k', 'look.json'), 'w'))
FWD = h1.fwd
if __name__ == '__main__':
    k = sys.argv.pop(1)
    if k == 'look':
        look()
    else:
        h1.Core, h1.fwd = (Given, fwd)
        h1.main()
