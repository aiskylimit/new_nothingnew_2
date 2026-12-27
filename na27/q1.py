import json, os, sys, time
import torch
import h1
from h1 import BASE, OUT, DEV, HEAD, PARTS, log
SRC = os.environ['LP_SRC']
N, MAXT = (int(os.environ.get('LP_N', '1000')), 700)

@torch.no_grad()
def main():
    name, s = sys.argv[1:3]
    MOD = os.environ.get('LP_MOD', 'ouro14')
    A, W = (os.path.join(SRC, 'k', MOD, f'{name}_{s}_4.jsonl'), os.path.join(SRC, 'big', MOD, name + '.pt'))
    out = os.path.join(OUT, 'k', f'{name}_{s}.jsonl')
    if os.path.exists(out):
        return log('was there')
    while not (os.path.exists(A) and (name == 'base' or os.path.exists(W))):
        log(f'waiting for {name} {s}')
        time.sleep(120)
    from transformers import AutoTokenizer
    MD = os.path.join(BASE, 'models', MOD)
    tok = AutoTokenizer.from_pretrained(MD)
    h1.OUT = SRC
    _, E = h1.data(tok, int(os.environ.get('LP_LIM', '0')))
    m = h1.Core.load(MD, dtype=torch.bfloat16 if DEV != 'cpu' else torch.float32, device=DEV, n_loops=4)
    m.requires_grad_(False)
    ctx, par = h1.add(m, 0)
    P, _ = torch.load(W, weights_only=False)
    [p.copy_(q) for p, q in zip(par, P)]
    m.requires_grad_(False)
    R, t0, X = ([json.loads(l) for l in open(A)][:N], time.time(), [])
    g = torch.zeros(4, 7, device=DEV)
    g[:, 6] = 1.0
    for v, on in enumerate((o for p in PARTS for o in p)):
        g[list(on), v] = 2.0
    for r, (q, _) in zip(R, E[s]):
        p = tok(HEAD.format(q=q) + " Let's think step by step.", add_special_tokens=False)['input_ids']
        y = tok(r['text'], add_special_tokens=False)['input_ids'][:MAXT]
        if not y:
            continue
        x = h1.fwd(m, torch.tensor([p + y], device=DEV).expand(7, -1), ctx, g)[-1][:, len(p) - 1:-1]
        a = [0.0] * 6
        for c in range(0, len(y), 128):
            z = m.lm_head(x[:, c:c + 128]).float()
            M = (z[0:6:2] + z[1:6:2]) / 2
            f = z[6].log_softmax(-1)
            t = torch.tensor(y[c:c + 128], device=DEV)
            a[0] += float(sum(((M[i] - M[j]).var(-1, unbiased=False).sum() for i, j in ((0, 1), (0, 2), (1, 2)))) / 3)
            a[1] += float(sum(((z[2 * i] - z[2 * i + 1]).var(-1, unbiased=False).sum() for i in range(3))) / 3)
            a[2] += float((M.mean(0) - z[6]).var(-1, unbiased=False).sum())
            a[3] += float(-(f.exp() * f).sum())
            a[4] += float(-f.gather(1, t[:, None]).sum())
            a[5] += float((z[:6].argmax(-1) != z[6].argmax(-1)).float().mean(0).sum())
        X.append({'i': r['i'], 'len': len(y), 'end': r['end'], **{k: v / len(y) for k, v in zip(('spread', 'halves', 'to_full', 'entropy', 'nll', 'flips'), a)}})
        if len(X) % 200 == 0:
            log(f'{name} {s}: {len(X)}/{len(R)} {time.time() - t0:.0f}s')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + '.tmp', 'w') as f:
        f.write(''.join((json.dumps(x) + '\n' for x in X)))
    os.replace(out + '.tmp', out)
    log(f'{name} {s} done')
if __name__ == '__main__':
    main()
