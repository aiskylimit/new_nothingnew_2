"""Full fine-tune of a base student on (prompt, answer) pairs; loss on the answer only."""
import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import plain_prompt, read_jsonl


def load_pairs(prompts_path, source, teacher_gen):
    rows = read_jsonl(prompts_path)
    keep_path = os.path.join(os.path.dirname(prompts_path), "sft_keep.json")
    if os.path.exists(keep_path):
        keep = set(json.load(open(keep_path)))
        rows = [r for r in rows if r["id"] in keep]
    if source == "human":
        return [(r["prompt"], r["human"]) for r in rows]
    gen = {}
    for g in read_jsonl(teacher_gen):  # first complete (not length-truncated) sample
        for t, f in zip(g["samples"], g["finish"]):
            if f != "length" and t:
                gen[g["id"]] = t
                break
    return [(r["prompt"], gen[r["id"]]) for r in rows if gen.get(r["id"])]


def encode(tok, pairs, max_len):
    data = []
    for p, a in pairs:
        pi = tok(plain_prompt(p), add_special_tokens=False)["input_ids"]
        ai = tok(" " + a.strip() + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(pi) > max_len * 3 // 4:
            continue
        ids = (pi + ai)[:max_len]
        labels = ([-100] * len(pi) + ai)[:max_len]
        data.append((ids, labels))
    return data


def batches(data, bs, rng):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [data[j] for j in idx[i:i + bs]]


def collate(b, pad):
    L = max(len(x[0]) for x in b)
    ids = torch.full((len(b), L), pad, dtype=torch.long)
    lab = torch.full((len(b), L), -100, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for i, (x, y) in enumerate(b):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, lab, att


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--teacher_gen", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "config.json")):
        print(f"sft: exists, skip {a.out}")
        raise SystemExit
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.student)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pairs = load_pairs(a.prompts, a.source, a.teacher_gen)
    if a.limit:
        pairs = pairs[: a.limit]
    data = encode(tok, pairs, a.max_len)
    model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32).to(dev)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    accum = max(1, a.bs // a.micro)
    steps = a.epochs * math.ceil(len(data) / a.bs)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    rng = random.Random(a.seed)
    step, t0 = 0, time.time()
    model.train()
    for ep in range(a.epochs):
        for big in batches(data, a.bs, rng):
            ntok = sum(sum(1 for t in y if t != -100) for _, y in big)
            tot = 0.0
            for i in range(0, len(big), a.micro):
                ids, lab, att = (t.to(dev) for t in collate(big[i:i + a.micro], pad))
                with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    logits = model(input_ids=ids, attention_mask=att).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)).float(), lab[:, 1:].reshape(-1),
                    ignore_index=-100, reduction="sum") / ntok
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == steps:
                print(f"sft: step {step}/{steps} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"sft: done {a.out} examples={len(data)} steps={step} {time.time() - t0:.0f}s")
