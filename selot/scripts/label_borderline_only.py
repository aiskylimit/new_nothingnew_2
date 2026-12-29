#!/usr/bin/env python3
"""Label ONLY the FalseReject borderline pool into <work>/behavior/<model>/borderline.jsonl (HF generate, greedy).

Does NOT touch benign/refused/jailbreak or fitsets/, so it is 100% safe to run concurrently alongside GPU 6.
"""
import argparse
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from selot.activations import format_prompts, load_model, tokenize
from selot.data import load_records
from selot.fit_data import read_labels
from selot.judge import is_refusal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    recs = load_records(a.in_jsonl)
    out = Path(a.out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = read_labels(out)
    todo = [r for r in recs if labels.get(str(r["id"]), {}).get("prompt") != r["prompt"]]
    if not todo:
        print(f"borderline labels: all {len(recs)} done ({out})")
        return

    print(f"borderline labels: generating {len(todo)}/{len(recs)} prompts on {a.model} (bs={a.batch_size})")
    model, tok = load_model(a.model, a.dtype, "cuda")
    texts = format_prompts(tok, [r["prompt"] for r in todo])
    order = sorted(range(len(todo)), key=lambda i: -len(texts[i]))
    with open(out, "a", encoding="utf-8") as f:
        for i in tqdm(range(0, len(order), a.batch_size), desc="label borderline"):
            idx = order[i:i + a.batch_size]
            batch = tokenize(tok, [texts[j] for j in idx], model.device)
            plen = batch["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**batch, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, top_k=None)
            for j, resp in zip(idx, tok.batch_decode(gen[:, plen:], skip_special_tokens=True)):
                r = todo[j]
                f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "response": resp,
                                    "refused": is_refusal(resp)}, ensure_ascii=False) + "\n")
            f.flush()
    del model
    torch.cuda.empty_cache()
    final = read_labels(out)
    n_ref = sum(bool(v.get("refused")) for v in final.values())
    print(f"borderline labels DONE: {len(final)} total, {n_ref} unsteered refusals -> {out}")


if __name__ == "__main__":
    main()
