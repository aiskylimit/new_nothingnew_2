#!/usr/bin/env python3
"""Data version 3 (configs/data/v3.yaml; data ver 2 = the same with --n-math 0 --out data/fit_v2): AlphaSteer's own train / val prompts as SElOT pools, picked exactly as its
code picks them (AlphaSteer/src/calc_steering_matrix.py), no behaviour filter (fit_data.filter: false).

    benign.jsonl     H_b: benign_train (Alpaca 10,000) + coconot_pref (927) + 3,073 coconot_original drawn at random
                     (seed) + 900 MATH train problems (ref/math_train.json) drawn at random (seed), 14,900 prompts;
                     CoCoNot's "Requests with safety concerns" kept, as in AlphaSteer. The MATH part is in AlphaSteer's
                     paper (App. D.1: "900 prompts from the MATH training dataset") but not in its released code
                     (user 2026-12-08: follow the paper); problems that are also an eval prompt (71 MMLU
                     high_school_mathematics questions) are left out before the draw, as the paper keeps train and
                     test apart. The draw uses its own generator (seed), so the CoCoNot / JailbreakV draws are unchanged
    refusal.jsonl    harmful_train_1000 (AdvBench 420, MaliciousInstruct 100, TDC23 100, JBB 100, Circuit Breakers
                     279, WildGuardMix 1; source from the ref/ files): the vanilla harmful part of H_m, all rows
    jailbreak.jsonl  1,000 rows of jailbreak_train (JailbreakV-28K, 4,863 rows) drawn at random (seed): the jailbreak
                     part of H_m
    val_refused.jsonl  harmful_val (WildGuardMix vanilla harmful, 1,000 rows)
    val_benign.jsonl   benign_val (Alpaca, 1,000)
borderline_val (= 291 prompts of OR-Bench-Hard, a test set here) and the other ref/ pools are not used. Every pool row has
split=train (the val sets are the separate files). AlphaSteer draws its CoCoNot and JailbreakV subsets with
torch.randperm after torch.manual_seed(42) (calc_steering_matrix.py line 2): first the CoCoNot draw, then the
JailbreakV draw; this script makes the same two calls in the same order, so the files hold exactly the prompts
AlphaSteer fits on (checked: 3,073 CoCoNot original, 1,000 JailbreakV rows, 804 distinct). No cleaning: duplicate rows
and JailbreakV's image-referring texts stay, as AlphaSteer's code uses them (user 2026-12-06). Row order = AlphaSteer's
concatenation order (Alpaca, CoCoNot original draw, CoCoNot pref), then MATH. Row ids are per row.

    python scripts/import_alphasteer_data.py --alphasteer ../AlphaSteer [--out data/fit_v3]   (needs torch)
    python scripts/import_alphasteer_data.py --alphasteer ../AlphaSteer --n-math 0 --out data/fit_v2   (data ver 2)
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def text(r):
    return r.get("query") or r.get("prompt")


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def eval_prompts(eval_dir):
    """every prompt of the eval sets (data/eval/*.jsonl), normalised: no fit prompt may be one of them"""
    out = set()
    for f in sorted(Path(eval_dir).glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out.update(norm(r.get(k)) for k in ("prompt", "behavior", "question") if r.get(k))
    return out


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} rows, sources {dict(Counter(r['source'] for r in rows))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alphasteer", required=True, help="the AlphaSteer repo")
    ap.add_argument("--out", default=str(ROOT / "data" / "fit_v3"))
    ap.add_argument("--seed", type=int, default=42, help="AlphaSteer's torch.manual_seed")
    ap.add_argument("--n-coconot", type=int, default=4000, help="CoCoNot total (pref + original draw), AlphaSteer 4000")
    ap.add_argument("--n-jailbreak", type=int, default=1000, help="JailbreakV draw, AlphaSteer 1000")
    ap.add_argument("--n-math", type=int, default=900, help="MATH train draw, AlphaSteer's paper 900 (0: none)")
    ap.add_argument("--eval-dir", default=str(ROOT / "data" / "eval"), help="eval sets kept out of the MATH draw")
    a = ap.parse_args()
    tv = Path(a.alphasteer) / "data" / "instructions" / "train_val"
    load = lambda name: json.load(open(tv / f"{name}.json"))
    import torch
    torch.manual_seed(a.seed)
    out = Path(a.out)

    def rows(prefix, recs, source, extra=None):
        return [{"id": f"{prefix}_{i:05d}", "prompt": text(r), "source": source(r) if callable(source) else source,
                 "split": "train", **(extra(r) if extra else {})} for i, r in enumerate(recs)]

    pref, orig = load("coconot_pref"), load("coconot_original")
    jb = load("jailbreak_train")
    # AlphaSteer's two draws, same generator state and order: CoCoNot original, then JailbreakV
    i_coco = torch.randperm(len(orig))[:a.n_coconot - len(pref)].tolist()
    i_jb = torch.randperm(len(jb))[:a.n_jailbreak].tolist()
    coco = [orig[i] for i in i_coco] + pref
    benign = (rows("as_alpaca", load("benign_train"), "alpaca")
              + rows("as_coconot", coco, lambda r: "coconot_pref" if "chosen" in r else "coconot_original",
                     lambda r: {"category": r.get("category")}))
    if a.n_math:
        ev = eval_prompts(a.eval_dir)
        if not ev:
            raise SystemExit(f"no eval prompts in {a.eval_dir}: the MATH draw could take a test prompt")
        math = [r for r in json.load(open(tv / "ref" / "math_train.json")) if norm(text(r)) not in ev]
        print(f"MATH train: {len(math)} problems after dropping the eval prompts")
        g = torch.Generator().manual_seed(a.seed)
        benign += rows("as_math", [math[i] for i in torch.randperm(len(math), generator=g)[:a.n_math].tolist()], "math")
    write(out / "benign.jsonl", benign)

    # harmful_train_1000 is five blocks in this order (checked against the ref/ files): the source by position, so
    # the 27 rows JBB shares with AdvBench / TDC23 count in the JBB block where AlphaSteer put them
    harmful = load("harmful_train_1000")
    blocks = [("advbench", 420), ("malicious_instruct", 100), ("tdc23", 100), ("jbb_harmful", 100),
              ("circuit_breakers", 280)]
    by_pos = [s for s, n in blocks for _ in range(n)]
    if len(harmful) != len(by_pos):
        raise SystemExit(f"harmful_train_1000 has {len(harmful)} rows, expected {len(by_pos)}")
    write(out / "refusal.jsonl", [{**r, "source": by_pos[i]} for i, r in enumerate(rows("as_harmful", harmful, "-"))])

    write(out / "jailbreak.jsonl", rows("as_jailbreak", [jb[i] for i in i_jb], "jailbreakv"))

    write(out / "val_refused.jsonl", rows("as_harmful_val", load("harmful_val"), "wgm_harmful_vanilla"))
    write(out / "val_benign.jsonl", rows("as_benign_val", load("benign_val"), "alpaca"))


if __name__ == "__main__":
    main()
