"""Diversity and cross-model similarity metrics over eval generations.

Model keys (file names in out/eval/): T_<teacher>, B_<student>, S_<student>__<source>__s<seed>.
Meaning metric = NoveltyBench v1.0 classifier procedure (yimingzhang/deberta-v3-large-generation-similarity,
128 tokens per text, threshold 0.102, exact-equality shortcut, head-matching partition).
"""
import argparse
import itertools
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from common import MODELS, OUT, SEEDS, SOURCES, STUDENTS, TEACHERS, read_jsonl

THR = 0.102
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Texts:
    def __init__(self):
        self.idx, self.items = {}, []

    def add(self, t):
        if t not in self.idx:
            self.idx[t] = len(self.items)
            self.items.append(t)
        return self.idx[t]


def classifier_scores(texts, pairs, cls_dir, tok_dir, bs):
    tok = AutoTokenizer.from_pretrained(tok_dir)
    model = AutoModelForSequenceClassification.from_pretrained(cls_dir).to(DEV).eval()
    enc = [tok.encode(t, truncation=True, max_length=128, add_special_tokens=False) for t in texts]
    order = sorted(range(len(pairs)), key=lambda k: len(enc[pairs[k][0]]) + len(enc[pairs[k][1]]))
    out = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(order), bs):
        chunk = order[s:s + bs]
        seqs, tts = [], []
        for k in chunk:
            a, b = enc[pairs[k][0]], enc[pairs[k][1]]
            ids = [tok.cls_token_id] + a + [tok.sep_token_id] + b + [tok.sep_token_id]
            first = len(a) + 2
            seqs.append(ids)
            tts.append([0] * first + [1] * (len(ids) - first))
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        tt = torch.zeros((len(seqs), L), dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, (x, y) in enumerate(zip(seqs, tts)):
            ids[i, :len(x)] = torch.tensor(x); tt[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
        with torch.inference_mode(), torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            lg = model(input_ids=ids.to(DEV), token_type_ids=tt.to(DEV), attention_mask=att.to(DEV)).logits
        out[chunk] = lg.float().softmax(-1)[:, 1].cpu().numpy()
        if (s // bs) % 200 == 0:
            print(f"metrics: classifier {s + len(chunk)}/{len(pairs)} pairs {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return out


def embed(texts, name, bs):
    path = os.path.join(MODELS, name)
    tok = AutoTokenizer.from_pretrained(path)
    last_token = "Qwen3-Embedding" in name
    if last_token:
        tok.padding_side = "left"
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    vecs = []
    for s in range(0, len(texts), bs):
        b = tok(texts[s:s + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            h = model(**b).last_hidden_state.float()
        if last_token:
            v = h[:, -1]
        else:
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        vecs.append(torch.nn.functional.normalize(v, dim=-1).cpu())
    del model
    return torch.cat(vecs).numpy()


def rouge_l(a, b):
    x, y = a.split(), b.split()
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y):
            cur.append(prev[j] + 1 if xi == yj else max(prev[j + 1], cur[j]))
        prev = cur
    l = prev[-1]
    if l == 0:
        return 0.0
    p, r = l / len(x), l / len(y)
    return 2 * p * r / (p + r)


def distinct2(samples):
    grams = [tuple(s.split()[i:i + 2]) for s in samples for i in range(max(0, len(s.split()) - 1))]
    return len(set(grams)) / len(grams) if grams else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default=os.path.join(OUT, "eval"))
    ap.add_argument("--out", default=os.path.join(OUT, "metrics", "metrics.json"))
    ap.add_argument("--cls", default=os.path.join(MODELS, "deberta-v3-large-generation-similarity"))
    ap.add_argument("--cls_tok", default=os.path.join(MODELS, "deberta-v3-large"))
    ap.add_argument("--embedders", default="Qwen3-Embedding-0.6B,all-mpnet-base-v2")
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()
    t_start = time.time()

    gens = {}
    for f in sorted(os.listdir(a.eval_dir)):
        if f.endswith(".jsonl"):
            gens[f[:-6]] = {r["id"]: r["samples"] for r in read_jsonl(os.path.join(a.eval_dir, f))}
    models = sorted(gens)
    pids = sorted(set.intersection(*[set(g) for g in gens.values()]))
    teachers = [m for m in models if m.startswith("T_")]
    others = [m for m in models if not m.startswith("T_")]
    print(f"metrics: {len(models)} models, {len(pids)} shared prompts")

    texts = Texts()
    tid = {m: [[texts.add(s) for s in gens[m][p]] for p in pids] for m in models}

    # pairs of model keys (head, other) for cross-model meaning/embedding metrics
    cross = [(t, o) for t in teachers for o in others] + [(t1, t2) for t1 in teachers for t2 in teachers if t1 != t2]
    st = list(STUDENTS)
    for sd in SEEDS:
        for s1, s2 in itertools.product(SOURCES, SOURCES):
            m1, m2 = f"S_{st[0]}__{s1}__s{sd}", f"S_{st[1]}__{s2}__s{sd}"
            if m1 in gens and m2 in gens:
                cross.append((m1, m2))
    if f"B_{st[0]}" in gens and f"B_{st[1]}" in gens:
        cross.append((f"B_{st[0]}", f"B_{st[1]}"))
    perm = list(range(len(pids)))
    random.Random(0).shuffle(perm)

    need = {}
    for m in models:
        for p in range(len(pids)):
            ids = tid[m][p]
            for i, j in itertools.combinations(range(len(ids)), 2):
                need[(ids[i], ids[j])] = None
    for h, o in cross:
        for p in range(len(pids)):
            for x in tid[h][p]:
                for y in tid[o][p]:
                    need[(x, y)] = None
    if len(teachers) >= 2:  # null: different prompts
        for p in range(len(pids)):
            for x in tid[teachers[0]][perm[p]]:
                for y in tid[teachers[1]][p]:
                    need[(x, y)] = None
    pairs = [k for k in need if texts.items[k[0]] != texts.items[k[1]]]
    print(f"metrics: {len(texts.items)} unique texts, {len(pairs)} classifier pairs")
    sc = classifier_scores(texts.items, pairs, a.cls, a.cls_tok, a.bs)
    score = dict(zip(pairs, sc.tolist()))

    def eq(x, y):
        return x == y or texts.items[x] == texts.items[y] or score.get((x, y), 0.0) > THR

    res = {"prompt_ids": pids, "threshold": THR, "models": {}, "pairs": [], "null": {}}
    for m in models:
        ncls, d2 = [], []
        for p in range(len(pids)):
            heads = []
            for x in tid[m][p]:
                if not any(eq(h, x) for h in heads):
                    heads.append(x)
            ncls.append(len(heads))
            d2.append(distinct2(gens[m][pids[p]]))
        res["models"][m] = {"distinct": float(np.mean(ncls)), "distinct_pp": ncls, "distinct2": float(np.mean(d2))}

    def match_frac(h, o, pmap=None):
        vals = []
        for p in range(len(pids)):
            hp = tid[h][pmap[p] if pmap else p]
            ok = [any(eq(x, y) for x in hp) for y in tid[o][p]]
            vals.append(float(np.mean(ok)))
        return vals

    embs = {}
    for e in a.embedders.split(","):
        embs[e] = embed(texts.items, e, 256)
        print(f"metrics: embedded with {e}")
    for m in models:
        res["models"][m]["intra_emb"] = {}
        for e, V in embs.items():
            vals = []
            for p in range(len(pids)):
                X = V[tid[m][p]]
                G = X @ X.T
                n = len(X)
                vals.append(float((G.sum() - np.trace(G)) / (n * (n - 1))))
            res["models"][m]["intra_emb"][e] = float(np.mean(vals))
    for h, o in cross:
        rec = {"head": h, "other": o, "match_pp": match_frac(h, o), "emb_pp": {}, "emb": {}}
        rec["match"] = float(np.mean(rec["match_pp"]))
        for e, V in embs.items():
            vals = [float((V[tid[h][p]] @ V[tid[o][p]].T).mean()) for p in range(len(pids))]
            rec["emb_pp"][e] = vals
            rec["emb"][e] = float(np.mean(vals))
        rl = [np.mean([rouge_l(x, y) for x in gens[h][pids[p]][:2] for y in gens[o][pids[p]][:2]]) for p in range(len(pids))]
        rec["rougeL"] = float(np.mean(rl))
        res["pairs"].append(rec)
    if len(teachers) >= 2:
        t1, t2 = teachers[:2]
        res["null"]["diff_prompt_match"] = float(np.mean(match_frac(t1, t2, perm)))
        for e, V in embs.items():
            res["null"][f"diff_prompt_emb_{e}"] = float(np.mean([(V[tid[t1][perm[p]]] @ V[tid[t2][p]].T).mean() for p in range(len(pids))]))
    res["seconds"] = time.time() - t_start
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f)
    print(f"metrics: wrote {a.out} in {res['seconds']:.0f}s")
