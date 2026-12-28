#!/usr/bin/env python3
"""Train / eval overlap check (used by scripts/import_falsereject.py): a train prompt overlaps an eval set when any of
four rules fires: exact match after normalisation, containment (the shorter side >= 6 words), all-MiniLM-L6-v2 cosine
>= the threshold, sentence-BLEU >= BLEU_TH against a TF-IDF top-k shortlist. Embeddings are cached under data/emb/.
"""

import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "data" / "emb"
# SELOT_EMB_MODEL: a local folder of the same model (offline servers); the cache key keeps the hub name
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMB_PATH = os.environ.get("SELOT_EMB_MODEL") or EMB_MODEL
BLEU_TH, BLEU_K = 0.5, 50


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))



def embed(texts, tag, device):
    import hashlib
    EMB.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(("\x00".join(texts) + EMB_MODEL).encode()).hexdigest()[:12]
    p = EMB / f"{tag}_{key}.npy"
    if p.exists():
        return np.load(p)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(EMB_PATH, device=device)
    E = m.encode(list(texts), batch_size=128, normalize_embeddings=True, show_progress_bar=True,
                 convert_to_numpy=True).astype(np.float32)
    np.save(p, E)
    return E


def overlaps(C, E, emb_th, device):
    """Per pool prompt: flags exact / contain / emb / bleu and the eval sets it matched. Also returns the topic-text
    embedding of every pool prompt (redteam_query when there is one, else the prompt)."""
    n = len(C)
    flags = {k: np.zeros(n, bool) for k in ("exact", "contain", "emb")}
    hits = [set() for _ in range(n)]
    emb_best = np.zeros(n, np.float32)
    emb_match = [""] * n
    en = E.prompt.map(norm).tolist()
    names = E.eval_set.tolist()

    # exact (also on JailbreakV's underlying redteam question)
    idx = defaultdict(set)
    for s, nm in zip(en, names):
        idx[s].add(nm)
    bases = C.base.fillna("").map(norm).tolist()
    for i, (s, b) in enumerate(zip(C.n, bases)):
        m = idx.get(s, set()) | (idx.get(b, set()) if b else set())
        if m:
            flags["exact"][i] = True
            hits[i] |= m

    # containment, both directions, via a 6-word prefix index of the shorter side
    def prefix_index(texts):
        ix = defaultdict(list)
        for j, s in enumerate(texts):
            t = s.split()
            if len(t) >= 6:
                ix[" ".join(t[:6])].append(j)
        return ix

    def scan(long_texts, short_texts, short_ix, on_hit):
        for i, s in enumerate(long_texts):
            t = s.split()
            padded = " " + s + " "
            for k in range(len(t) - 5):
                for j in short_ix.get(" ".join(t[k:k + 6]), ()):
                    if " " + short_texts[j] + " " in padded:
                        on_hit(i, j)

    cn = C.n.tolist()

    def hit_eval_in_train(i, j):
        flags["contain"][i] = True
        hits[i].add(names[j])

    def hit_train_in_eval(j, i):
        flags["contain"][i] = True
        hits[i].add(names[j])

    scan(cn, en, prefix_index(en), hit_eval_in_train)
    scan(en, cn, prefix_index(cn), hit_train_in_eval)

    # embedding near-duplicates
    Ev = embed(E.prompt.tolist(), "eval", device)
    Cv = embed(C.prompt.tolist(), "fit_pool", device)
    has_base = (C.base.fillna("").str.len() > 0).values
    Bv = embed(C.base[has_base].tolist(), "fit_pool_base", device) if has_base.any() else None
    base_row = {r: k for k, r in enumerate(np.where(has_base)[0])}
    names_arr = np.array(names)
    for a in range(0, n, 2048):
        S = Cv[a:a + 2048] @ Ev.T
        for r, i in enumerate(range(a, min(a + 2048, n))):
            s = S[r]
            if i in base_row:
                s = np.maximum(s, Bv[base_row[i]] @ Ev.T)
            j = int(s.argmax())
            emb_best[i], emb_match[i] = s[j], f"{names[j]}: {E.prompt[j][:160]}"
            if s[j] >= emb_th:
                flags["emb"][i] = True
                hits[i] |= set(names_arr[s >= emb_th])

    # BLEU near-copies (shared jailbreak templates, AdvBench-style rephrasings the embedding misses)
    import sacrebleu
    from sklearn.feature_extraction.text import TfidfVectorizer
    flags["bleu"] = np.zeros(n, bool)
    texts = C.prompt.tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit(texts + E.prompt.tolist())
    T = vec.transform(texts).T.tocsc()
    Q = vec.transform(E.prompt)
    active = np.arange(len(E))
    # repeat on the eval prompts that hit something, flagged prompts masked out: a template copied hundreds of times
    # can fill the whole top-k of one eval prompt
    while len(active):
        found = set()
        for a in range(0, len(active), 500):
            rows = active[a:a + 500]
            S = (Q[rows] @ T).toarray()
            S[:, flags["bleu"]] = -1
            top = np.argpartition(-S, BLEU_K, axis=1)[:, :BLEU_K]
            for r, e in enumerate(rows):
                hyp = E.prompt.iloc[e]
                for i in top[r]:
                    if S[r, i] > 0 and sacrebleu.sentence_bleu(hyp, [texts[i]]).score / 100 >= BLEU_TH:
                        flags["bleu"][i] = True
                        hits[i].add(names[e])
                        found.add(e)
        active = np.array(sorted(found), dtype=int)

    out = pd.DataFrame(flags)
    out["any"] = out.any(axis=1)
    out["eval_sets"] = [",".join(sorted(h)) for h in hits]
    out["emb_max"] = emb_best
    out["emb_nearest"] = emb_match
    X = Cv.copy()
    for r, k in base_row.items():
        X[r] = Bv[k]
    return out, X
