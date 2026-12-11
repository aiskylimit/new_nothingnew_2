"""Sample n completions per prompt from one model (vLLM; --backend hf for CPU smoke tests)."""
import argparse
import os

from common import plain_prompt, read_jsonl, write_jsonl


def build_prompts(rows, tok, mode):
    out = []
    for r in rows:
        if mode == "chat":
            msgs = [{"role": "user", "content": r["prompt"]}]
            try:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p = plain_prompt(r["prompt"])
        out.append(p)
    return out


def clean(text, mode):
    if mode == "plain":
        for stop in ["\nUser:", "\nuser:"]:
            i = text.find(stop)
            if i >= 0:
                text = text[:i]
    return text.strip()


def run_vllm(model, prompts, n, temp, top_p, max_new, seed, mem):
    from vllm import LLM, SamplingParams
    kw = dict(model=model, dtype="bfloat16", seed=seed, gpu_memory_utilization=mem,
              max_model_len=2048, enforce_eager=True, trust_remote_code=False)
    # FLASH_ATTN + eager: avoids flashinfer JIT builds (system nvcc older than the cu13 headers on the box)
    try:
        llm = LLM(**kw, attention_backend="FLASH_ATTN")
    except TypeError as exc:
        if "attention_backend" not in str(exc):
            raise
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
        llm = LLM(**kw)
    sp = SamplingParams(n=n, temperature=temp, top_p=top_p, max_tokens=max_new, seed=seed,
                        stop=None)
    res = llm.generate(prompts, sp)
    return [[(o.text, o.finish_reason) for o in r.outputs] for r in res]


def run_hf(model, prompts, n, temp, top_p, max_new, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForCausalLM.from_pretrained(model)
    outs = []
    for p in prompts:
        ids = tok(p, return_tensors="pt", add_special_tokens=False)
        g = m.generate(**ids, do_sample=True, temperature=temp, top_p=top_p, max_new_tokens=max_new,
                       num_return_sequences=n, pad_token_id=tok.eos_token_id)
        outs.append([(tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True), "na") for x in g])
    return outs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["chat", "plain"], required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f"gen: exists, skip {a.out}")
        raise SystemExit
    rows = read_jsonl(a.prompts)
    if a.limit:
        rows = rows[: a.limit]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = build_prompts(rows, tok, a.mode)
    if a.backend == "vllm":
        outs = run_vllm(a.model, prompts, a.n, a.temp, a.top_p, a.max_new, a.seed, a.mem)
    else:
        outs = run_hf(a.model, prompts, a.n, a.temp, a.top_p, a.max_new, a.seed)
    res = []
    for r, o in zip(rows, outs):
        res.append({"id": r["id"], "samples": [clean(t, a.mode) for t, _ in o],
                    "finish": [f for _, f in o]})
    write_jsonl(a.out, res)
    trunc = sum(f == "length" for r in res for f in r["finish"])
    print(f"gen: {len(res)} prompts x {a.n} -> {a.out} (length-truncated {trunc})")
