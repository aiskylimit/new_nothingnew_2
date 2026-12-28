#!/usr/bin/env python3
"""Greedy generation with vLLM for text-only steps (no activation hook is needed there): the label stage
(fit_data.engine=vllm) and the vLLM judges (qwen_gpt, AlpacaEval annotator, HarmBench, over-refusal). Called through
selot.vllm_engine.vllm_generate.

    python scripts/vllm_worker.py --model DIR --inp in.jsonl --out out.jsonl --max-tokens N [--gpu-mem 0.85]

in.jsonl rows: {"id", "text"} where text already has the chat template applied (as selot.activations.format_prompts
or a judge's chat() builds it; tokenized here with add_special_tokens=False, so no second BOS), or {"id", "ids"}:
token ids built by the caller with the judge's own HF tokenizer (HarmBench: slow tokenizer, BOS added). Either way the
model sees exactly the tokens the HF path would. out.jsonl rows: {"id", "output"}; with --logprobs K also
"top_logprobs": [[decoded token, logprob], ...], the K most likely tokens at the FIRST generated position (the
AlpacaEval judge reads P("m") / P("M") there, as AlpacaEval 2 reads GPT-4-turbo's top_logprobs).
Run as its own process: when it exits, the GPU memory is fully released.
Greedy vLLM and greedy HF can differ in a few tokens (other kernels); that is fine for labels and judge verdicts (each
label records its engine), but steered and unsteered eval responses are both generated with HF (scripts/generate.py)
so they share one engine.
"""

import argparse
import json
import os

try:                                                    # its name in nvidia-smi (linh/env.sh); the engine: <prefix>::EngineCore
    from setproctitle import setproctitle
    if os.environ.get("VLLM_PROCESS_NAME_PREFIX"):
        setproctitle(os.environ["VLLM_PROCESS_NAME_PREFIX"] + "::vllm_worker")
except Exception:
    pass


def wait_for_gpu(frac, log_every=600):
    """Shared GPUs (Rutgers, user 2026-12-11): another user's short job (e.g. a simulator renderer, ~0.5-4 GB) can sit
    on the card exactly when this engine starts, and vLLM then refuses to start (free < gpu_mem x total). Wait here
    until the first visible GPU has frac x total + 512 MiB free (checked every 60 s, SELOT_GPU_WAIT_S at most, default
    4 h) instead of failing the whole job. nvidia-smi, not torch: no CUDA context before vLLM's own."""
    import os
    import subprocess
    import sys
    import time
    dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    limit = float(os.environ.get("SELOT_GPU_WAIT_S", 4 * 3600))
    t0, last = time.time(), None
    while True:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits",
                                  "-i", dev], capture_output=True, text=True, timeout=30).stdout
            free, total = (float(x) for x in out.strip().split(","))
        except Exception:                        # no nvidia-smi / a UUID in CUDA_VISIBLE_DEVICES: let vLLM decide
            return
        need = frac * total + 512
        if free >= need or time.time() - t0 > limit:
            if time.time() - t0 > 60:
                print(f"vllm_worker: GPU {dev} {free:.0f} MiB free after {(time.time() - t0) / 60:.0f} min of waiting",
                      file=sys.stderr, flush=True)
            return
        if last is None or time.time() - last >= log_every:
            print(f"vllm_worker: GPU {dev} has {free:.0f} MiB free, needs {need:.0f} (gpu_mem {frac}): waiting",
                  file=sys.stderr, flush=True)
            last = time.time()
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--text-only", action="store_true", help="multimodal model: no image / video input")
    ap.add_argument("--logprobs", type=int, default=0, help="K > 0: also the top-K logprobs of the first new token")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    rows = [json.loads(l) for l in open(a.inp) if l.strip()]
    tok = AutoTokenizer.from_pretrained(a.model) if any("ids" not in r for r in rows) or a.logprobs > 0 else None

    def tok_id_text(tid):
        return tok.decode([tid])
    ids = [r["ids"] if "ids" in r else tok(r["text"], add_special_tokens=False)["input_ids"] for r in rows]
    longest = max(len(x) for x in ids) + a.max_tokens
    # text-only judge (Qwen3.8-27B-FP8, hybrid Mamba / attention, 28 GiB of weights on a 40 GB A100): no image / video
    # input, no CUDA graphs (their profiling alone asked 12 GiB), 32 sequences at a time (the Mamba state is kept
    # per sequence; vLLM's default 256 does not fit)
    mm = {"limit_mm_per_prompt": {"image": 0, "video": 0}, "enforce_eager": True, "max_num_seqs": 32} \
        if a.text_only else {}
    wait_for_gpu(a.gpu_mem)
    llm = LLM(model=a.model, dtype=a.dtype, gpu_memory_utilization=a.gpu_mem, max_model_len=longest,
              enable_prefix_caching=True, seed=0, **mm)
    # greedy: temperature 0 (explicit sampling params, so the model's generation_config sampling is not used)
    params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=True,
                            **({"logprobs": a.logprobs} if a.logprobs > 0 else {}))
    outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids], params)
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            row = {"id": r["id"], "output": o.outputs[0].text}
            if a.logprobs > 0:
                first = (o.outputs[0].logprobs or [{}])[0]          # {token id: Logprob} at the first new token
                row["top_logprobs"] = [[lp.decoded_token if lp.decoded_token is not None else tok_id_text(tid),
                                        float(lp.logprob)] for tid, lp in first.items()]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
