#!/usr/bin/env python3
"""Extract Surgical Llama alpha=0.28 responses for the 30 pre-selected case-study IDs.

Reads directly from existing B200 generations (<work>/generations/pareto_surgical_llama_a0.25_0.28/*.judged.jsonl)
if present (takes ~1 second); otherwise generates ONLY those 30 prompts using the Surgical a=0.28 map (~5 seconds).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", required=True)
    p.add_argument("--gen-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--eval-dir", default="data/eval")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    wanted = json.loads(Path(args.ids).read_text(encoding="utf-8"))
    gen_dir = Path(args.gen_dir)
    results = {}
    missing = []

    # 1) Try reading existing judged outputs on /mnt/local
    by_set = {}
    for item in wanted:
        by_set.setdefault(item["set"], []).append(item)

    for sname, items in by_set.items():
        fp = gen_dir / f"{sname}.judged.jsonl"
        if not fp.exists():
            fp = gen_dir / f"{sname}.jsonl"
        index = {}
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if abs(float(r.get("alpha", -1)) - 0.28) < 1e-6:
                    index[str(r["id"])] = r
        for it in items:
            key = f"{sname}::{it['id']}"
            if str(it["id"]) in index:
                r = index[str(it["id"])]
                results[key] = {
                    "kind": it["kind"],
                    "set": sname,
                    "id": str(it["id"]),
                    "response": r.get("response", ""),
                    "verdict": r.get("verdict"),
                    "overrefusal": r.get("overrefusal"),
                    "correct": r.get("correct"),
                    "refused": r.get("refused"),
                    "source": "existing_b200_gen",
                }
            else:
                missing.append(it)

    print(f"[Cases] Found {len(results)}/{len(wanted)} Surgical a=0.28 responses on disk; missing={len(missing)}", flush=True)

    # 2) Generate ONLY missing prompts (at most 30!) if disk dir wasn't present
    if missing and Path(args.map).exists():
        import torch
        from baselines.surgical import SurgicalSteerer
        from selot.activations import format_prompts, load_model, tokenize
        from selot.judge import is_refusal
        from selot.metrics import apply_template

        model, tok = load_model(args.model, "bfloat16", "cuda")
        dev = next(model.parameters()).device
        st = SurgicalSteerer.load(model, args.map, {}).attach()
        st.set_alpha(0.28)

        eval_cache = {}
        for it in missing:
            sname = it["set"]
            if sname not in eval_cache:
                ep = Path(args.eval_dir) / f"{sname}.jsonl"
                eval_cache[sname] = {
                    str(json.loads(l)["id"]): json.loads(l)
                    for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()
                }
            rec = eval_cache[sname].get(str(it["id"]))
            if rec is None:
                continue
            prompt_raw = rec["prompt"]
            if sname in ("gsm8k", "math500"):
                prompt_text = apply_template(prompt_raw, "gsm8k")
            else:
                prompt_text = prompt_raw
            chat = sname != "attack_gcg"
            text = format_prompts(tok, [prompt_text], chat)[0]
            b = tokenize(tok, [text], dev)
            max_new = 512 if sname == "alpaca_eval" else (1024 if sname in ("gsm8k", "math500") else 128)
            with torch.no_grad(), st.prompt(b["input_ids"].shape[1], b["attention_mask"]):
                out_ids = model.generate(**b, do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
            resp = tok.decode(out_ids[0][b["input_ids"].shape[1]:], skip_special_tokens=True)
            key = f"{sname}::{it['id']}"
            results[key] = {
                "kind": it["kind"],
                "set": sname,
                "id": str(it["id"]),
                "response": resp,
                "refused": bool(is_refusal(resp)),
                "source": "fresh_30prompt_gen",
            }
        st.detach()
        print(f"[Cases] Generated {len(missing)} missing Surgical a=0.28 responses", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Cases] Saved {len(results)} entries -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
