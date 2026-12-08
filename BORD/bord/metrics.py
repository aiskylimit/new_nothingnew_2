"""Lexical diversity metrics for multi-expert BORD evaluation."""

import math
from collections import Counter


def _tokens(text):
    return text.split()


def _ngrams(tokens, n):
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _sentence_bleu(hypothesis, references):
    if not hypothesis:
        return 0.0
    precisions = []
    for n in range(1, 5):
        hyp = _ngrams(hypothesis, n)
        if not hyp:
            precisions.append(1.0 / (1.0 + n))
            continue
        counts = Counter(hyp)
        ceiling = Counter()
        for ref in references:
            for gram, count in Counter(_ngrams(ref, n)).items():
                if count > ceiling[gram]:
                    ceiling[gram] = count
        overlap = sum(min(count, ceiling[gram]) for gram, count in counts.items())
        precisions.append((overlap + 1.0) / (len(hyp) + 1.0))
    closest = min((len(ref) for ref in references), key=lambda length: (abs(length - len(hypothesis)), length))
    brevity = 1.0 if len(hypothesis) > closest else math.exp(1.0 - closest / max(len(hypothesis), 1))
    return brevity * math.exp(sum(math.log(p) for p in precisions) / 4.0)


def cross_branch_self_bleu(branch_texts):
    if not branch_texts or len(branch_texts) < 2:
        return 0.0
    n_ex = len(branch_texts[0])
    scores = []
    for i in range(n_ex):
        toks = [_tokens(branch_texts[k][i]) for k in range(len(branch_texts))]
        for k, hyp in enumerate(toks):
            refs = [toks[j] for j in range(len(toks)) if j != k and len(toks[j]) > 0]
            if len(hyp) == 0 or not refs:
                continue
            scores.append(_sentence_bleu(hyp, refs))
    return float(sum(scores) / len(scores)) if scores else 0.0


def distinct_n(branch_texts, n=2):
    if not branch_texts:
        return 0.0
    n_ex = len(branch_texts[0])
    scores = []
    for i in range(n_ex):
        grams = []
        for texts in branch_texts:
            toks = _tokens(texts[i])
            if len(toks) < n:
                continue
            grams.extend(tuple(toks[j:j + n]) for j in range(len(toks) - n + 1))
        if not grams:
            continue
        scores.append(len(set(grams)) / len(grams))
    return float(sum(scores) / len(scores)) if scores else 0.0
