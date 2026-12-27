"""AlpacaEval win rates (the judge: selot.judge.QwenAlpacaJudge, AlpacaEval 2's annotator on Qwen3.8-27B-FP8).

win_rates compares two responses per prompt by a score (tie = half a win), as AlpacaEval does with a judge;
the length-controlled rate follows AlpacaEval 2's idea: a logistic fit of win ~ tanh(length difference / its std),
read at length difference 0.
"""

import math
from typing import List, Optional, Sequence



def win_rates(r_a: Sequence[float], r_b: Sequence[float], len_a: Sequence[int], len_b: Sequence[int]):
    """(win rate, length-controlled win rate) of responses a over b, paired per prompt; tie = 0.5"""
    wins = [1.0 if x > y else 0.5 if x == y else 0.0 for x, y in zip(r_a, r_b)]
    if not wins:
        return None, None
    return sum(wins) / len(wins), _lc(wins, [a - b for a, b in zip(len_a, len_b)])


def pref_rates(p_a: Sequence[float], len_a: Sequence[int], len_b: Sequence[int]):
    """(win rate, length-controlled win rate) of a over b from a judge's preference P(a better) per prompt (the
    AlpacaEval judge, selot.judge.QwenAlpacaJudge: a soft win, as AlpacaEval 2 averages its weighted preferences)"""
    if not p_a:
        return None, None
    wins = [float(p) for p in p_a]
    return sum(wins) / len(wins), _lc(wins, [a - b for a, b in zip(len_a, len_b)])


def _lc(wins: List[float], dlen: List[int]) -> Optional[float]:
    sd = math.sqrt(sum(d * d for d in dlen) / len(dlen) - (sum(dlen) / len(dlen)) ** 2)
    if sd == 0 or len(set(wins)) < 2 and 0.5 not in wins:
        return sum(wins) / len(wins)       # no length effect to remove, or a single class
    from sklearn.linear_model import LogisticRegression
    x = [[math.tanh(d / sd)] for d in dlen]
    # a tie is half a win and half a loss
    X = x + x
    y = [1] * len(wins) + [0] * len(wins)
    w = wins + [1 - v for v in wins]
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(X, y, sample_weight=w)
    return float(1 / (1 + math.exp(-fit.intercept_[0])))
