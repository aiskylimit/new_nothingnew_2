import hashlib
import json
import os
import sys
import time
import numpy as np
import torch

def embeddings(model_dir):
    from safetensors import safe_open
    for f in sorted(os.listdir(model_dir)):
        if f.endswith('.safetensors'):
            with safe_open(os.path.join(model_dir, f), 'pt') as g:
                for k in g.keys():
                    if k.endswith('embed_tokens.weight'):
                        return g.get_tensor(k).float().numpy()
    raise SystemExit('no embed_tokens.weight')

def knn(E, k=64, block=2048):
    X = torch.from_numpy(E).double()
    sq = (X * X).sum(1)
    n = X.shape[0]
    nbr = np.empty((n, k), dtype=np.int64)
    for s in range(0, n, block):
        d2 = sq[s:s + block, None] + sq[None] - 2 * X[s:s + block] @ X.T
        d2[torch.arange(d2.shape[0]), torch.arange(s, s + d2.shape[0])] = float('inf')
        v, i = torch.topk(d2, k + 8, largest=False)
        v, i = (v.numpy(), i.numpy())
        for r in range(v.shape[0]):
            o = np.lexsort((i[r], v[r]))[:k]
            if v[r][o[-1]] >= v[r].max():
                row = d2[r].numpy()
                nbr[s + r] = np.lexsort((np.arange(n), row))[:k]
                KNN_FULL_ROWS.append(s + r)
            else:
                nbr[s + r] = i[r][o]
    return nbr
KNN_FULL_ROWS = []

def _dist(E, a, b):
    d = E[a] - E[b]
    return float(np.sqrt(np.dot(d, d)))

def nn_vord(E, nbr):
    n = E.shape[0]
    visited = np.zeros(n, dtype=bool)
    vord = np.empty(n, dtype=np.int64)
    cur, fallbacks = (0, 0)
    Ed = E.astype(np.float64)
    sq = np.einsum('ij,ij->i', Ed, Ed)
    tol_base = 1e-09 * (sq.max() * 2) + 1e-12
    gpu = torch.cuda.is_available()
    if gpu:
        G, gsq, gvis = (torch.from_numpy(Ed).cuda(), torch.from_numpy(sq).cuda(), torch.zeros(n, dtype=torch.bool, device='cuda'))
    for t in range(n):
        vord[t] = cur
        visited[cur] = True
        if gpu:
            gvis[cur] = True
        if t % 5000 == 0:
            print(f'  nn_vord step {t}/{n} fallbacks {fallbacks}', flush=True)
        if t == n - 1:
            break
        nxt = -1
        for c in nbr[cur]:
            if not visited[c]:
                nxt = int(c)
                break
        if nxt < 0:
            fallbacks += 1
            if gpu:
                approx = (gsq - 2.0 * (G @ G[cur]) + gsq[cur]).masked_fill_(gvis, float('inf'))
                cand = torch.nonzero(approx <= approx.min() + 2 * tol_base).squeeze(-1).cpu().numpy()
            else:
                approx = sq - 2.0 * (Ed @ Ed[cur]) + sq[cur]
                approx[visited] = np.inf
                cand = np.flatnonzero(approx <= approx.min() + 2 * tol_base)
            d = Ed[cand] - Ed[cur]
            d2 = np.einsum('ij,ij->i', d, d)
            nxt = int(cand[np.lexsort((cand, d2))[0]])
        cur = nxt
    return (vord, fallbacks)

def vord_len(E, vord):
    d = E[vord] - E[np.roll(vord, -1)]
    return float(np.sqrt(np.einsum('ij,ij->i', d, d)).sum())

def refine(E, vord, nbr, max_sweeps=20):
    n = len(vord)
    memo = {}

    def dist(E, a, b):
        k = (a, b) if a < b else (b, a)
        v = memo.get(k)
        if v is None:
            v = memo[k] = _dist(E, a, b)
        return v
    pos = np.empty(n, dtype=np.int64)
    pos[vord] = np.arange(n)
    sweeps, moves = (0, 0)
    for sweep in range(max_sweeps):
        improved = False
        sweeps += 1
        for a in range(n):
            b = int(vord[(pos[a] + 1) % n])
            dab = dist(E, a, b)
            for c in nbr[a]:
                c = int(c)
                d = int(vord[(pos[c] + 1) % n])
                if c == b or d == a or c == a:
                    continue
                delta = dist(E, a, c) + dist(E, b, d) - dab - dist(E, c, d)
                if delta < 0:
                    i, j = ((pos[a] + 1) % n, pos[c])
                    if i <= j:
                        seg = vord[i:j + 1][::-1].copy()
                        vord[i:j + 1] = seg
                        pos[seg] = np.arange(i, j + 1)
                    else:
                        i2, j2 = ((j + 1) % n, (i - 1) % n)
                        seg = vord[i2:j2 + 1][::-1].copy()
                        vord[i2:j2 + 1] = seg
                        pos[seg] = np.arange(i2, j2 + 1)
                    moves += 1
                    improved = True
                    break
        print(f'  refine sweep {sweeps} moves so far {moves}', flush=True)
        if not improved:
            break
    return (vord, sweeps, moves)

def canonical(vord):
    n = len(vord)
    k = int(np.flatnonzero(vord == 0)[0])
    t = np.roll(vord, -k)
    if t[1] > t[-1]:
        t = np.concatenate([[0], t[1:][::-1]])
    return t

def main(model_dir, out):
    t0 = time.time()
    E = embeddings(model_dir)
    nbr = knn(E)
    t1 = time.time()
    vord, fb = nn_vord(E, nbr)
    L0 = vord_len(E, vord)
    t2 = time.time()
    vord, sweeps, moves = refine(E, vord.copy(), nbr)
    vord = canonical(vord)
    L1 = vord_len(E, vord)
    assert sorted(vord.tolist()) == list(range(E.shape[0])), 'not a bijection'
    np.save(out, vord.astype(np.int32))
    meta = {'model_dir': model_dir, 'n': int(E.shape[0]), 'sha256_ids': hashlib.sha256(vord.astype('<i4').tobytes()).hexdigest(), 'len_nn': L0, 'len_final': L1, 'knn_full_sort_rows': len(KNN_FULL_ROWS), 'nn_fallbacks': fb, 'sweeps': sweeps, 'moves': moves, 'sec_knn': round(t1 - t0, 1), 'sec_nn': round(t2 - t1, 1), 'sec_2opt': round(time.time() - t2, 1)}
    json.dump(meta, open(out[:-4] + '.json', 'w'), indent=1)
    print(json.dumps(meta))
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
