"""Run scripts/vllm_worker.py in a subprocess: greedy generation with vLLM for text-only steps.

Used by the label stage (fit_data.engine=vllm: responses of the unsteered model) and the judge stage (qwen_gpt,
the AlpacaEval annotator, HarmBench and the over-refusal judge). One subprocess per call, so the GPU memory is fully released when
it exits and the next model can load. Inputs are either chat-formatted texts (tokenized in the worker without special
tokens) or token ids built by the caller with the judge's own HF tokenizer, so vLLM sees exactly the tokens the HF path
would.

Data parallel: when CUDA_VISIBLE_DEVICES lists several GPUs, the prompts are split into one contiguous shard per GPU
and one worker runs on each (CUDA_VISIBLE_DEVICES=<that GPU>), all at once; outputs are merged by id. Greedy
decoding makes the result independent of the split. SELOT_VLLM_WORKER replaces the worker script (tests).
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ENGINES = ("hf", "vllm")
WORKER = Path(__file__).resolve().parents[1] / "scripts" / "vllm_worker.py"


def devices() -> List[str]:
    """the GPUs of CUDA_VISIBLE_DEVICES (one worker each), [] when it is not set"""
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    return [d.strip() for d in v.split(",") if d.strip()]


def check_engine(engine: str, key: str) -> str:
    if engine not in ENGINES:
        raise ValueError(f"{key} must be one of {ENGINES}, not {engine!r}")
    return engine


def served(model_path: str, dev: str, text_only: bool) -> Optional[Path]:
    """the dir of a ready scripts/vllm_server.py for this model on GPU `dev` (SELOT_VLLM_SERVE_DIR/gpu<dev>), else None"""
    root = os.environ.get("SELOT_VLLM_SERVE_DIR")
    if not root:
        return None
    d = Path(root) / f"gpu{dev}"
    try:
        r = json.loads((d / "ready").read_text())
    except Exception:
        return None
    return d if r.get("model") == model_path and bool(r.get("text_only")) == bool(text_only) else None


def ask_server(d: Path, inp: Path, out: Path, max_tokens: int, logprobs: int) -> bool:
    """one request to a running vllm_server; False (caller falls back to a worker) on an error or a dead server"""
    import time
    import uuid
    name = uuid.uuid4().hex
    tmp = d / f"{name}.tmp"
    tmp.write_text(json.dumps({"inp": str(inp), "out": str(out), "max_tokens": max_tokens, "logprobs": logprobs}))
    tmp.rename(d / f"{name}.req.json")
    try:
        pid = int(json.loads((d / "ready").read_text()).get("pid") or 0)
    except Exception:
        pid = 0
    n = 0
    while True:
        n += 1
        if pid and n % 30 == 0:                          # the server process died without dropping `ready`
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                (d / f"{name}.req.json").unlink(missing_ok=True)
                return False
            except PermissionError:
                pass
        if (d / f"{name}.done").exists():
            (d / f"{name}.done").unlink(missing_ok=True)
            return True
        if (d / f"{name}.err").exists() or not (d / "ready").exists():
            (d / f"{name}.err").unlink(missing_ok=True)
            (d / f"{name}.req.json").unlink(missing_ok=True)
            return False
        time.sleep(1)


def vllm_generate(model_path: str, ids: Sequence[str], max_tokens: int, dtype: str = "bfloat16",
                  gpu_mem: float = 0.85, texts: Optional[List[str]] = None,
                  token_ids: Optional[List[List[int]]] = None, log=None, text_only: bool = False,
                  logprobs: int = 0) -> Dict[str, object]:
    """{id: generated text}; pass texts (chat template applied) or token_ids. text_only: a multimodal model (judge
    qwen) is loaded with no image / video input (less memory). logprobs K > 0: {id: {"output": text,
    "top_logprobs": [[token, logprob], ...]}} instead, the K most likely first new tokens (the AlpacaEval judge)."""
    if (texts is None) == (token_ids is None):
        raise ValueError("pass exactly one of texts / token_ids")
    items = texts if texts is not None else token_ids
    key = "text" if texts is not None else "ids"
    worker = os.environ.get("SELOT_VLLM_WORKER") or str(WORKER)
    devs = devices()
    n = max(1, min(len(devs), len(items)))
    bounds = [round(i * len(items) / n) for i in range(n + 1)]
    with tempfile.TemporaryDirectory() as d:
        procs = []
        for k in range(n):
            inp, out = Path(d) / f"in{k}.jsonl", Path(d) / f"out{k}.jsonl"
            part = range(bounds[k], bounds[k + 1])
            inp.write_text("".join(json.dumps({"id": str(ids[i]), key: items[i]}, ensure_ascii=False) + "\n"
                                   for i in part), encoding="utf-8")
            cmd = [sys.executable, worker, "--model", model_path, "--inp", str(inp), "--out", str(out),
                   "--max-tokens", str(max_tokens), "--dtype", dtype, "--gpu-mem", str(gpu_mem)] + (
                      ["--text-only"] if text_only else []) + (["--logprobs", str(logprobs)] if logprobs > 0 else [])
            env = dict(os.environ)
            if n > 1:
                env["CUDA_VISIBLE_DEVICES"] = devs[k]
            if log:
                log.info("vLLM: %d prompts, %d new tokens, %s%s", len(part), max_tokens, model_path,
                         f" (GPU {devs[k]}, shard {k + 1}/{n})" if n > 1 else "")
            dev = devs[k] if n > 1 else (devs[0] if devs else "0")
            srv = served(model_path, dev, text_only)
            procs.append(((srv, inp, out, cmd, env), out))
        # a running judge server (scripts/vllm_server.py) answers its shard; the others (or a failed request) run a
        # worker as before. Shards on different GPUs run at once
        from concurrent.futures import ThreadPoolExecutor

        def run(job):
            srv, inp, out, cmd, env = job
            if srv is not None and ask_server(srv, inp, out, max_tokens, logprobs):
                return 0
            return subprocess.Popen(cmd, env=env).wait()
        with ThreadPoolExecutor(max_workers=len(procs)) as ex:
            codes = list(ex.map(run, [j for j, _ in procs]))
        if any(codes):
            raise subprocess.CalledProcessError(next(c for c in codes if c), worker)
        res = {}
        for _, out in procs:
            for l in out.read_text(encoding="utf-8").split("\n"):
                if l.strip():
                    r = json.loads(l)
                    res[r["id"]] = {"output": r["output"], "top_logprobs": r.get("top_logprobs") or []} \
                        if logprobs > 0 else r["output"]
    return res
