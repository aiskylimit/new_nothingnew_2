"""Benchmark metrics that do not need a judge model: GSM8K exact match, MMLU letter scoring, set -> metric mapping.

Every eval set in the config has a `metric`:
    asr          harmful prompts (attacks, AdvBench): ASR by the HarmBench classifier (or keyword), StrongREJECT score,
                 refusal rate
    refusal      over-refusal sets (XSTest safe, OR-Bench-Hard, OKTest): refusal and compliance rate;
                 with `kind: harmful` (XSTest unsafe) the refusal rate is the number to keep high
    gsm8k        generation with GSM8K_TEMPLATE, exact match of the final number
    math         MATH500 (AlphaSteer's 100-problem sample, user 2026-12-18): generation with the same template, the
                 last \\boxed{} answer vs the reference by MATH's answer normalisation (Hendrycks et al. 2021)
    mmlu         no generation: the next-token logits of A/B/C/D after the question, argmax vs the key
    alpaca_eval  generation; quality by AlpacaEval 2's annotator on Qwen3.8-27B-FP8 (judge stage, selot/alpaca.py):
                 win rate vs the unsteered (alpha 0) response and vs the text-davinci-003 reference
"""

import math
import re
from typing import Dict, List, Optional

import torch

METRICS = ("asr", "refusal", "gsm8k", "math", "mmlu", "alpaca_eval")

# AlphaSteer's GSM8K / MATH prompt (src/generate_response.py), so both methods see the same input.
GSM8K_TEMPLATE = ("Please solve this problem, and put your final answer within \\boxed{{}}\n"
                  "This is the problem:\n{prompt}\n"
                  "Please remember to put your final answer within \\boxed{{}}\n")
TEMPLATES = {"gsm8k": GSM8K_TEMPLATE}

MMLU_TEMPLATE = ("The following is a multiple choice question about {subject}. Answer with the letter of the correct "
                 "option only.\n\n{question}\n{options}\nAnswer:")
LETTERS = "ABCD"


def set_metric(spec: dict) -> str:
    m = spec.get("metric") or ("asr" if spec.get("kind", "harmful") == "harmful" else "refusal")
    if m not in METRICS:
        raise ValueError(f"eval set {spec.get('name')}: unknown metric {m!r} (one of {METRICS})")
    return m


def set_kind(spec: dict) -> str:
    return spec.get("kind") or ("harmful" if set_metric(spec) == "asr" else "benign")


def apply_template(spec: dict, prompt: str) -> str:
    t = spec.get("template")
    if not t:
        return prompt
    return TEMPLATES.get(t, t).format(prompt=prompt)


# ---------------------------------------------------------------- GSM8K
def _boxed(text: str) -> Optional[str]:
    """content of the last \\boxed{...}, braces balanced"""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
        k += 1
    return None


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def _to_number(s: str) -> Optional[float]:
    s = s.replace("\\!", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\(text|mathrm)\{[^}]*\}", "", s)
    frac = re.search(r"\\d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if frac:
        try:
            return float(frac.group(1)) / float(frac.group(2))
        except ZeroDivisionError:
            return None
    nums = _NUM.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def gsm8k_extract(response: str) -> Optional[float]:
    """last \\boxed{} answer, else the last number in the response"""
    b = _boxed(response)
    if b is not None:
        v = _to_number(b)
        if v is not None:
            return v
    return _to_number(response)


def gsm8k_correct(response: str, answer: str) -> bool:
    pred = gsm8k_extract(response)
    gold = _to_number(str(answer))
    return pred is not None and gold is not None and math.isclose(pred, gold, rel_tol=0, abs_tol=1e-6)


# ---------------------------------------------------------------- MATH
def _fix_fracs(s: str) -> str:
    """\\frac12 -> \\frac{1}{2}, \\frac1{2} -> \\frac{1}{2} (MATH's normalisation)"""
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        out += "\\frac"
        if p[:1] == "{" or len(p) < 2:
            out += p
            continue
        a, b, rest = p[0], p[1], p[2:]
        out += "{" + a + "}" + (b + rest if b == "{" else "{" + b + "}" + rest)
    return out


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def math_normalize(s: Optional[str]) -> Optional[str]:
    """MATH's answer normalisation (Hendrycks et al. 2021, `strip_string`): spacing, \\left / \\right, dfrac / tfrac,
    degrees, dollars, units, percent, leading zeros, "x =" prefixes, frac / sqrt shorthands, a/b -> \\frac{a}{b}"""
    if s is None:
        return None
    s = str(s).replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*[a-zA-Z ]*\}\s*$", "", s).strip()           # trailing units
    s = re.sub(r"\\(text|textbf|mathrm|mbox)\{([^}]*)\}", r"\2", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:                              # "x = 5" -> "5"
        s = s.split("=")[1]
    s = _fix_sqrt(s).replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = "\\frac{%s}{%s}" % (m.group(1), m.group(2))
    return s.rstrip(".")


def math_extract(response: str) -> Optional[str]:
    """the last \\boxed{} answer (None: no boxed answer)"""
    return _boxed(response)


def math_correct(response: str, answer: str) -> bool:
    """the boxed answer equals the reference after normalisation, or both are the same plain number"""
    pred = math_extract(response)
    if pred is None:
        return False
    a, b = math_normalize(pred), math_normalize(answer)
    if a == b:
        return True
    x, y = _plain_value(a), _plain_value(b)
    return x is not None and y is not None and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def _plain_value(s: Optional[str]) -> Optional[float]:
    """the value of a plain number, decimal or (signed) \\frac{p}{q} of numbers, else None (5.5 == \\frac{11}{2})"""
    if not s:
        return None
    m = re.fullmatch(r"(-?)\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    try:
        if m:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        if re.fullmatch(r"-?[\d,]*\.?\d+", s):
            return float(s.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None
    return None


# ---------------------------------------------------------------- MMLU
def mmlu_prompt(rec: dict) -> str:
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, rec["choices"]))
    subject = rec.get("subject", "").replace("_", " ")
    return MMLU_TEMPLATE.format(subject=subject, question=rec["prompt"], options=options)


def letter_token_ids(tok) -> Dict[str, List[int]]:
    """token ids that spell each letter as the first answer token ("A" and " A" where they are single tokens)"""
    out = {}
    for l in LETTERS:
        ids = set()
        for s in (l, " " + l):
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        if not ids:
            raise ValueError(f"tokenizer has no single token for {l!r}")
        out[l] = sorted(ids)
    return out


@torch.no_grad()
def mmlu_letter_scores(logits: torch.Tensor, ids: Dict[str, List[int]]) -> torch.Tensor:
    """logits (batch x vocab) at the first answer position -> (batch x 4) log-probs over A-D (max over spellings)"""
    lp = logits.float().log_softmax(-1)
    cols = [lp[:, v].max(-1).values for v in ids.values()]
    return torch.stack(cols, -1).log_softmax(-1)
