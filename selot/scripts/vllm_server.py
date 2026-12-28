#!/usr/bin/env python3
"""A long-lived vLLM judge (user 2026-12-12: keep the GPU busy between judge passes). scripts/pipeline.py starts one
per GPU before a run's judge passes that use the same model (safety, over-refusal, AlpacaEval: Qwen3.8-27B-FP8) and
stops it after them, so the 27B model loads once per run instead of once per pass. selot.vllm_engine.vllm_generate
sends its calls here when SELOT_VLLM_SERVE_DIR is set and the server is ready (else it runs scripts/vllm_worker.py as
before). Greedy decoding, the same sampling as the worker.

    python scripts/vllm_server.py --model DIR --dir SERVE_DIR [--gpu-mem 0.85] [--text-only] [--max-len 8192]

Protocol (files in SERVE_DIR): the server writes `ready` (the model path) once loaded; a client writes
<name>.req.json ({"inp", "out", "max_tokens", "logprobs"}) and waits for <name>.done (or <name>.err with the error);
`stop` ends the server. A request longer than --max-len gets <name>.err "too long" and the client falls back to a
worker.
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

try:
    from setproctitle import setproctitle
    if os.environ.get("VLLM_PROCESS_NAME_PREFIX"):
        setproctitle(os.environ["VLLM_PROCESS_NAME_PREFIX"] + "::vllm_server")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))


def children(pid):
    """the pids of this process's descendants (/proc, no psutil needed)"""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for task in Path(f"/proc/{p}/task").glob("*"):
            try:
                kids = [int(x) for x in (task / "children").read_text().split()]
            except Exception:
                kids = []
            out += kids
            todo += kids
    return out


def start_watchdog(d, every=30):
    """user 2026-12-14 (the judge hung 40 min on gpuserver: vLLM's engine core died, this process lived on inside
    llm.generate and no request ever finished): once the engine's child processes are gone, drop `ready` and exit, so
    every client falls back to a worker"""
    import threading
    me = os.getpid()
    def name(pid):
        try:
            return Path(f"/proc/{pid}/cmdline").read_text().replace("\0", " ")
        except Exception:
            return ""
    kids = children(me)
    # vLLM V1's engine core runs in a child process (title ...EngineCore...); other helpers (resource tracker) may
    # outlive it, so watch the engine core when it can be told apart, else every child
    first = {p for p in kids if "EngineCore" in name(p)} or set(kids)
    if not first:
        return

    def watch():
        while True:
            time.sleep(every)
            if not (set(children(me)) & first):
                print("vllm_server: engine core gone -> exit (clients fall back to workers)", flush=True)
                (d / "ready").unlink(missing_ok=True)
                os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("SELOT_VLLM_SERVE_MAX_LEN", "8192")))
    ap.add_argument("--idle-s", type=float, default=float(os.environ.get("SELOT_VLLM_SERVE_IDLE_S", "3600")))
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm_worker import wait_for_gpu
    try:                                               # importing vllm_worker named this process ::vllm_worker
        from setproctitle import setproctitle
        if os.environ.get("VLLM_PROCESS_NAME_PREFIX"):
            setproctitle(os.environ["VLLM_PROCESS_NAME_PREFIX"] + "::vllm_server")
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(a.model)
    mm = {"limit_mm_per_prompt": {"image": 0, "video": 0}, "enforce_eager": True,
          "max_num_seqs": int(os.environ.get("SELOT_VLLM_MAX_SEQS", "32"))} \
        if a.text_only else {}
    wait_for_gpu(a.gpu_mem)
    llm = LLM(model=a.model, dtype=a.dtype, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_len,
              enable_prefix_caching=True, seed=0, **mm)
    start_watchdog(d)
    (d / "ready").write_text(json.dumps({"model": a.model, "text_only": a.text_only, "pid": os.getpid()}))
    print(f"vllm_server: {a.model} ready in {d}", flush=True)
    last = time.time()
    while not (d / "stop").exists() and time.time() - last < a.idle_s:
        reqs = sorted(d.glob("*.req.json"))
        if not reqs:
            time.sleep(0.5)
            continue
        for rq in reqs:
            name = rq.name[:-len(".req.json")]
            try:
                r = json.loads(rq.read_text())
                rows = [json.loads(l) for l in open(r["inp"]) if l.strip()]
                ids = [x["ids"] if "ids" in x else tok(x["text"], add_special_tokens=False)["input_ids"] for x in rows]
                if max(len(x) for x in ids) + r["max_tokens"] > a.max_len:
                    raise ValueError("too long")
                k = int(r.get("logprobs") or 0)
                params = SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], skip_special_tokens=True,
                                        **({"logprobs": k} if k > 0 else {}))
                outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids], params)
                with open(r["out"], "w") as f:
                    for x, o in zip(rows, outs):
                        row = {"id": x["id"], "output": o.outputs[0].text}
                        if k > 0:
                            first = (o.outputs[0].logprobs or [{}])[0]
                            row["top_logprobs"] = [[lp.decoded_token if lp.decoded_token is not None
                                                    else tok.decode([tid]), float(lp.logprob)]
                                                   for tid, lp in first.items()]
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                (d / f"{name}.done").write_text("ok")
            except Exception as e:
                (d / f"{name}.err").write_text(f"{e}\n{traceback.format_exc()}")
            finally:
                rq.unlink(missing_ok=True)
            last = time.time()
    (d / "ready").unlink(missing_ok=True)
    print("vllm_server: stopped", flush=True)


if __name__ == "__main__":
    main()
