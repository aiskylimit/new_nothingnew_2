"""Fast multi-GPU Data-Parallel vLLM (+ fast HF fallback) evaluator for GPT-2 5-benchmark x 5-seed protocol.

Matches MiniLLM / AMiD / WASD GPT-2 evaluation fairness:
  - 5 benchmarks: Dolly, Self-Instruct, Vicuna, S-NI (sinst/11_), UnNI (uinst/11_, dev_num=10000)
  - 5 seeds: 10, 20, 30, 40, 50
  - Sampling: do_sample=True, temperature=1.0, top_p=1.0, top_k=0 (disabled), no_repeat_ngram_size=6
  - Length: max_prompt_length=256, max_length=512 (max_new_tokens=256)
  - Exact same output directory layout, log.txt format, answers.jsonl, preds.txt, and parse_result.py summary.

Performance improvements over legacy DeepSpeed single-GPU evaluate.py:
  1. Uses ALL visible GPUs (e.g. GPU 6 & 7) via Data-Parallel worker processes (1 engine/GPU).
  2. Uses vLLM PagedAttention + continuous batching + CUDA graphs + O(1) V1 NoRepeatNGramLogitsProcessor.
  3. Loads the model ONCE per GPU for all 5 benchmarks x 5 seeds (instead of 25 separate torchrun launches).
  4. Parallelizes CPU ROUGE-L scoring across worker processes.
  5. Auto-repairs MiniLLM checkpoints missing tied transformer.wte.weight before vLLM loads them.
  6. Automatic fast multi-GPU HF fallback (no DeepSpeed, length-sorted batching, O(1) n-gram processor,
     output_scores=False) if vLLM is unavailable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


BENCHMARKS = [
    # (metric_dir_name, data_name, rel_subdir, default_dev_num)
    ("dolly-512", "dolly", "dolly", -1),
    ("self_inst-512", "self_inst", "self-inst", -1),
    ("vicuna-512", "vicuna", "vicuna", -1),
    ("sinst_11_-512", "sinst_11_", os.path.join("sinst", "11_"), -1),
    ("uinst_11_-512", "uinst_11_", os.path.join("uinst", "11_"), 10000),
]


def eval_rel_name_from_tag(tag: str) -> str:
    parts = tag.strip("/").split("/")
    if parts[-1].isdigit():
        return ("_".join(parts[:-1]) + "/" + parts[-1]) if len(parts) > 1 else parts[-1]
    return "_".join(parts)


def parse_gpu_ids(gpu_ids_arg: Optional[str]) -> List[str]:
    raw = gpu_ids_arg if gpu_ids_arg is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [g.strip() for g in raw.split(",") if g.strip()]
    if ids:
        return ids
    import torch

    n = torch.cuda.device_count()
    return [str(i) for i in range(max(1, n))]


def _prepare_model_for_vllm(model_dir: str, tmp_dir: str) -> str:
    """Ensure checkpoint has tied transformer.wte.weight and tokenizer files for vLLM.

    Uses safetensors.torch.load_file directly on CPU (avoiding HF meta-tensor issues).
    """
    model_dir = os.path.abspath(model_dir)
    sf_path = os.path.join(model_dir, "model.safetensors")
    needs_wte_fix = False
    if os.path.isfile(sf_path):
        from safetensors import safe_open

        with safe_open(sf_path, framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            if "lm_head.weight" in keys and "transformer.wte.weight" not in keys:
                needs_wte_fix = True

    if not needs_wte_fix:
        return model_dir

    # Materialize a repaired copy once in tmp_dir so vLLM loads identical weights.
    key_hash = hashlib.sha1(model_dir.encode("utf-8")).hexdigest()[:12]
    safe_base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(model_dir))
    out_dir = os.path.join(tmp_dir, "vllm_prepared_models", f"{safe_base}_{key_hash}")
    ready_flag = os.path.join(out_dir, ".ready")
    if os.path.isfile(ready_flag):
        return out_dir

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[prepare] repairing missing tied transformer.wte.weight for vLLM -> {out_dir}", flush=True)

    from safetensors.torch import load_file, save_file

    tensors = load_file(sf_path, device="cpu")
    tensors["transformer.wte.weight"] = tensors["lm_head.weight"].clone().contiguous()
    save_file(tensors, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})

    # Copy config & tokenizer metadata files (skip weight binaries we just rewrote)
    for fname in os.listdir(model_dir):
        if fname in ("model.safetensors", "pytorch_model.bin") or fname.endswith(".safetensors"):
            continue
        src = os.path.join(model_dir, fname)
        dst = os.path.join(out_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, dst)

    with open(ready_flag, "w", encoding="utf-8") as f:
        f.write(model_dir + "\n")
    return out_dir


def _load_benchmark_items(
    data_dir: str,
    tokenizer: Any,
    max_prompt_length: int,
    dev_num: int,
) -> Tuple[List[List[int]], List[str], List[List[str]]]:
    """Load prompts, token IDs (truncated to max_prompt_length), and reference answers."""
    cand = os.path.join(data_dir, "valid_gpt2.jsonl")
    path = cand if os.path.isfile(cand) else os.path.join(data_dir, "valid.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if dev_num > 0:
        rows = rows[:dev_num]

    prompts_raw = [d["prompt"].replace("<n>", "\n") for d in rows]
    answers = [d["output"] if isinstance(d["output"], list) else [d["output"]] for d in rows]

    # Batch tokenize via fast rust tokenizer when available (10x faster than Python loop)
    enc = tokenizer(prompts_raw, add_special_tokens=True, truncation=True, max_length=max_prompt_length)
    prompt_ids_list: List[List[int]] = enc["input_ids"]
    query_strs = tokenizer.batch_decode(prompt_ids_list, skip_special_tokens=True)
    return prompt_ids_list, query_strs, answers


def _clean_response(text: str) -> str:
    idx = text.find("<|endoftext|>")
    if idx >= 0:
        text = text[:idx]
    return text.replace("<n>", "\n").strip()


def _score_chunk(args_tuple: Tuple[List[str], List[List[str]]]) -> Tuple[float, float, int]:
    """Worker function for parallel ROUGE-L & Exact Match computation."""
    preds, refs = args_tuple
    from rouge_metric import exact_match, metric_max_over_ground_truths, rouge

    em_sum = 0.0
    rouge_sum = 0.0
    for pred, gold in zip(preds, refs):
        em_sum += float(metric_max_over_ground_truths(exact_match, prediction=pred, ground_truths=gold))
        rouge_sum += float(metric_max_over_ground_truths(rouge, prediction=pred, ground_truths=gold))
    return em_sum, rouge_sum, len(preds)


def compute_metrics_parallel(
    predictions: List[str],
    references: List[List[str]],
    workers: int = 8,
    score_python: Optional[str] = None,
) -> Dict[str, float]:
    n = min(len(predictions), len(references))
    if n == 0:
        return {"exact_match": 0.0, "rougeL": 0.0}
    predictions = predictions[:n]
    references = references[:n]

    has_local_rouge = True
    try:
        import rouge_score  # noqa: F401
    except ImportError:
        has_local_rouge = False

    if not has_local_rouge:
        if not score_python:
            raise ImportError(
                "rouge_score is not installed in the vLLM python; pass --score-python <os-vdkl python>"
            )
        import subprocess
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump({"predictions": predictions, "references": references, "workers": workers}, tf)
            tmp_in = tf.name
        try:
            proc = subprocess.run(
                [score_python, os.path.abspath(__file__), "--score-only", tmp_in],
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(proc.stdout.strip().splitlines()[-1])
        finally:
            try:
                os.remove(tmp_in)
            except OSError:
                pass

    if workers <= 1 or n < 256:
        em_sum, rouge_sum, count = _score_chunk((predictions, references))
    else:
        num_chunks = min(workers, max(1, n // 128))
        chunk_size = (n + num_chunks - 1) // num_chunks
        chunks = [
            (predictions[i : i + chunk_size], references[i : i + chunk_size])
            for i in range(0, n, chunk_size)
        ]
        em_sum = 0.0
        rouge_sum = 0.0
        count = 0
        with ProcessPoolExecutor(max_workers=num_chunks) as ex:
            for e, r, c in ex.map(_score_chunk, chunks):
                em_sum += e
                rouge_sum += r
                count += c

    return {
        "exact_match": round(100.0 * em_sum / count, 4),
        "rougeL": round(100.0 * rouge_sum / count, 4),
    }


def _is_cached(save_dir: str, expected_dev_num: int) -> bool:
    log_path = os.path.join(save_dir, "log.txt")
    if not os.path.isfile(log_path):
        return False
    with open(log_path, "r", encoding="utf-8") as f:
        content = f.read()
    if "'rougeL'" not in content:
        return False
    # Guard against stale uinst runs that used --dev-num -1 instead of WASD official 10000
    if expected_dev_num > 0:
        args_path = os.path.join(save_dir, "args.json")
        if os.path.isfile(args_path):
            try:
                with open(args_path, "r", encoding="utf-8") as af:
                    prev = json.load(af)
                prev_dev = prev.get("dev_num")
                if prev_dev is not None and int(prev_dev) != int(expected_dev_num):
                    print(
                        f"[cache-stale] {save_dir}: prev dev_num={prev_dev} != expected {expected_dev_num}, re-evaluating",
                        flush=True,
                    )
                    return False
            except Exception:
                pass
    return True


def _run_hf_shard(
    model: Any,
    tokenizer: Any,
    device: Any,
    prompt_ids_shard: List[List[int]],
    seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    no_repeat_ngram_size: int,
    batch_size: int,
) -> Tuple[List[str], List[int]]:
    """Fast pure-PyTorch HF generation (no DeepSpeed, length-sorted, O(1) n-gram LP, output_scores=False)."""
    import torch
    from transformers import LogitsProcessorList

    from tools.vllm_ngram_lp import FastHFNoRepeatNGramLogitsProcessor

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    # Sort by prompt length to minimize padding waste (huge speedup without changing distribution)
    indexed = sorted(enumerate(prompt_ids_shard), key=lambda x: len(x[1]))
    out_texts = [""] * len(prompt_ids_shard)
    out_lens = [0] * len(prompt_ids_shard)

    with torch.inference_mode():
        for start in range(0, len(indexed), batch_size):
            chunk = indexed[start : start + batch_size]
            max_len = max(len(ids) for _, ids in chunk)
            max_len = max(1, max_len)
            bs = len(chunk)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
            for row_i, (_, ids) in enumerate(chunk):
                if not ids:
                    ids = [eos_id]
                seq_len = len(ids)
                input_ids[row_i, max_len - seq_len :] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[row_i, max_len - seq_len :] = 1

            lp = LogitsProcessorList()
            if no_repeat_ngram_size > 0:
                lp.append(FastHFNoRepeatNGramLogitsProcessor(no_repeat_ngram_size, pad_token_id=pad_id))

            gen_kwargs: Dict[str, Any] = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=True,
                logits_processor=lp,
                return_dict_in_generate=False,
                output_scores=False,
            )
            seqs = model.generate(**gen_kwargs)
            resp_ids = seqs[:, max_len:]
            decoded = tokenizer.batch_decode(resp_ids, skip_special_tokens=True)
            for (orig_idx, _), text, row_ids in zip(chunk, decoded, resp_ids.tolist()):
                # Count non-pad generated tokens until first EOS
                gen_len = 0
                for tid in row_ids:
                    if tid == eos_id:
                        break
                    gen_len += 1
                out_texts[orig_idx] = text
                out_lens[orig_idx] = gen_len

    return out_texts, out_lens


def _gpu_worker(
    worker_rank: int,
    gpu_id: str,
    cfg: Dict[str, Any],
    task_q: mp.Queue,
    result_q: mp.Queue,
) -> None:
    """Long-lived per-GPU worker: loads model ONCE (vLLM or fast HF fallback), serves all seeds."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["VLLM_LOGGING_LEVEL"] = os.environ.get("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ["PYTHONPATH"] = ROOT + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    import torch
    from transformers import AutoTokenizer

    torch.backends.cudnn.enabled = True
    torch.backends.cuda.matmul.allow_tf32 = True

    model_dir = cfg["model_dir"]
    backend_req = cfg["backend"]
    dtype_str = cfg["dtype"]
    max_length = cfg["max_length"]
    max_new_tokens = cfg["max_new_tokens"]
    no_repeat_ngram_size = cfg["no_repeat_ngram_size"]
    gpu_mem_util = cfg["gpu_memory_utilization"]
    max_num_seqs = cfg["max_num_seqs"]
    hf_batch_size = cfg["hf_batch_size"]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    active_backend = "hf"
    llm = None
    hf_model = None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if backend_req in ("auto", "vllm"):
        try:
            from vllm import LLM, SamplingParams  # noqa: F401

            llm_kwargs: Dict[str, Any] = dict(
                model=model_dir,
                tokenizer=model_dir,
                tensor_parallel_size=1,
                dtype=dtype_str,
                max_model_len=max_length,
                gpu_memory_utilization=gpu_mem_util,
                max_num_seqs=max_num_seqs,
                seed=42,
                disable_log_stats=True,
            )
            if no_repeat_ngram_size > 0:
                llm_kwargs["logits_processors"] = [
                    "tools.vllm_ngram_lp:VllmV1NoRepeatNGramLogitsProcessor"
                ]
            t_load = time.time()
            llm = LLM(**llm_kwargs)
            # 1-prompt dry-run verifies V1 engine + custom logits_processor + extra_args end-to-end
            smoke_sp_kwargs: Dict[str, Any] = dict(
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"] if cfg["top_k"] > 0 else -1,
                max_tokens=2,
                seed=10,
                skip_special_tokens=True,
            )
            if no_repeat_ngram_size > 0:
                smoke_sp_kwargs["extra_args"] = {"no_repeat_ngram_size": no_repeat_ngram_size}
            _ = llm.generate(
                [{"prompt_token_ids": [eos_id if eos_id is not None else 0]}],
                SamplingParams(**smoke_sp_kwargs),
                use_tqdm=False,
            )
            active_backend = "vllm"
            print(
                f"[worker {worker_rank} | GPU {gpu_id}] vLLM loaded & verified in {time.time() - t_load:.1f}s "
                f"(dtype={dtype_str}, max_num_seqs={max_num_seqs}, ngram={no_repeat_ngram_size})",
                flush=True,
            )
        except Exception as exc:
            if llm is not None:
                try:
                    del llm
                    llm = None
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if backend_req == "vllm":
                result_q.put(("init_error", worker_rank, f"vLLM init failed on GPU {gpu_id}: {exc}"))
                return
            print(
                f"[worker {worker_rank} | GPU {gpu_id}] vLLM unavailable ({exc}); falling back to fast multi-GPU HF",
                flush=True,
            )

    if active_backend == "hf":
        from transformers import AutoModelForCausalLM

        t_load = time.time()
        torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else (
            torch.float32 if dtype_str == "float32" else torch.float16
        )
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=False
        ).to(device)
        hf_model.eval()
        print(
            f"[worker {worker_rank} | GPU {gpu_id}] fast HF loaded in {time.time() - t_load:.1f}s "
            f"(dtype={torch_dtype}, bs={hf_batch_size}, ngram={no_repeat_ngram_size})",
            flush=True,
        )

    result_q.put(("ready", worker_rank, active_backend))

    while True:
        task = task_q.get()
        if task is None:
            break
        seed = task["seed"]
        indices: List[int] = task["indices"]
        prompt_ids_shard: List[List[int]] = task["prompt_ids"]

        t0 = time.time()
        try:
            if active_backend == "vllm":
                from vllm import SamplingParams

                sp_kwargs: Dict[str, Any] = dict(
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    top_k=cfg["top_k"] if cfg["top_k"] > 0 else -1,
                    max_tokens=max_new_tokens,
                    seed=seed,
                    stop_token_ids=[eos_id] if eos_id is not None else None,
                    skip_special_tokens=True,
                )
                if no_repeat_ngram_size > 0:
                    sp_kwargs["extra_args"] = {"no_repeat_ngram_size": no_repeat_ngram_size}
                sp = SamplingParams(**sp_kwargs)

                vllm_inputs = [
                    {"prompt_token_ids": (ids if ids else [eos_id])}
                    for ids in prompt_ids_shard
                ]
                outputs = llm.generate(vllm_inputs, sp, use_tqdm=(worker_rank == 0))
                texts = [o.outputs[0].text for o in outputs]
                lens = [len(o.outputs[0].token_ids) for o in outputs]
            else:
                texts, lens = _run_hf_shard(
                    hf_model,
                    tokenizer,
                    device,
                    prompt_ids_shard,
                    seed=seed,
                    max_new_tokens=max_new_tokens,
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    top_k=cfg["top_k"],
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    batch_size=hf_batch_size,
                )
            elapsed = time.time() - t0
            result_q.put(("done", worker_rank, seed, indices, texts, lens, elapsed))
        except Exception as exc:
            result_q.put(("error", worker_rank, f"seed={seed} on GPU {gpu_id} failed: {exc}"))
            return


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--score-only":
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)
        res = compute_metrics_parallel(
            payload["predictions"], payload["references"], workers=int(payload.get("workers", 8))
        )
        print(json.dumps(res))
        return

    parser = argparse.ArgumentParser(description="Fast multi-GPU vLLM evaluator for GPT-2 5 benchmarks x 5 seeds.")
    parser.add_argument("--model-path", required=True, help="Path to HF GPT-2 checkpoint directory")
    parser.add_argument("--eval-tag", required=True, help="Evaluation tag (same as run_eval.sh ckpt/tag arg)")
    parser.add_argument("--data-root", required=True, help="Root dir containing dolly, self-inst, vicuna, sinst, uinst")
    parser.add_argument("--eval-save-root", required=True, help="Root dir for eval_main outputs")
    parser.add_argument("--seeds", default="10,20,30,40,50")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-prompt-length", type=int, default=256)
    parser.add_argument("--uinst-dev-num", type=int, default=10000, help="WASD/MiniLLM official UnNI size (default 10000)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=6)
    parser.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--gpu-ids", default=None, help="Comma-separated GPU IDs (default: CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--hf-batch-size", type=int, default=256)
    parser.add_argument("--rouge-workers", type=int, default=8)
    parser.add_argument("--score-python", default=None, help="Fallback Python with rouge_score if vLLM venv lacks it")
    parser.add_argument("--tmp-dir", default=None)
    args = parser.parse_args()

    t_start = time.time()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_rel = eval_rel_name_from_tag(args.eval_tag)
    gpu_ids = parse_gpu_ids(args.gpu_ids)
    tmp_dir = args.tmp_dir or os.environ.get("TMPDIR") or "/tmp"

    bench_specs = []
    for metric_dir, data_name, rel_sub, default_dev in BENCHMARKS:
        dev_num = args.uinst_dev_num if data_name == "uinst_11_" else default_dev
        bench_specs.append((metric_dir, data_name, os.path.join(args.data_root, rel_sub), dev_num))

    # Determine which (seed -> list of uncached benchmarks) still need evaluation
    pending_by_seed: Dict[int, List[Tuple[str, str, str, int, str]]] = {}
    needed_benchmarks = set()
    for seed in seeds:
        todo = []
        for metric_dir, data_name, data_dir, dev_num in bench_specs:
            save_dir = os.path.join(args.eval_save_root, metric_dir, eval_rel, str(seed))
            if _is_cached(save_dir, expected_dev_num=dev_num):
                print(f"[eval] cached: {metric_dir} seed={seed}", flush=True)
            else:
                todo.append((metric_dir, data_name, data_dir, dev_num, save_dir))
                needed_benchmarks.add(metric_dir)
        if todo:
            pending_by_seed[seed] = todo

    if not pending_by_seed:
        print(f"[eval] all 5 benchmarks x {len(seeds)} seeds already cached for {args.eval_tag}", flush=True)
        return

    prepared_model_dir = _prepare_model_for_vllm(args.model_path, tmp_dir)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(prepared_model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load and tokenize each needed benchmark ONCE across all seeds
    t_data = time.time()
    bench_data: Dict[str, Tuple[List[List[int]], List[str], List[List[str]]]] = {}
    for metric_dir, data_name, data_dir, dev_num in bench_specs:
        if metric_dir not in needed_benchmarks:
            continue
        p_ids, q_strs, answers = _load_benchmark_items(
            data_dir, tokenizer, args.max_prompt_length, dev_num
        )
        bench_data[metric_dir] = (p_ids, q_strs, answers)
        print(f"[data] {metric_dir:<15} {len(p_ids):>6} examples loaded", flush=True)
    print(f"[data] tokenized all needed benchmarks in {time.time() - t_data:.2f}s", flush=True)

    num_gpus = len(gpu_ids)
    max_new_tokens = max(1, args.max_length - args.max_prompt_length)
    worker_cfg = dict(
        model_dir=prepared_model_dir,
        backend=args.backend,
        dtype=args.dtype,
        max_length=args.max_length,
        max_new_tokens=max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        hf_batch_size=args.hf_batch_size,
    )

    print(
        f"[eval] launching {num_gpus} GPU worker(s) on GPU(s) {','.join(gpu_ids)} "
        f"(backend={args.backend}, dtype={args.dtype}, ngram={args.no_repeat_ngram_size})",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    task_queues = [ctx.Queue() for _ in range(num_gpus)]
    result_q = ctx.Queue()
    workers = []
    for r, gid in enumerate(gpu_ids):
        p = ctx.Process(target=_gpu_worker, args=(r, gid, worker_cfg, task_queues[r], result_q))
        p.start()
        workers.append(p)

    def _poll_result(q: mp.Queue, procs: List[mp.Process]) -> Any:
        while True:
            try:
                return q.get(timeout=2.0)
            except queue.Empty:
                for p in procs:
                    if p.exitcode is not None and p.exitcode != 0:
                        raise RuntimeError(f"GPU worker process {p.pid} crashed with exit code {p.exitcode}")

    try:
        active_backends = {}
        for _ in range(num_gpus):
            msg = _poll_result(result_q, workers)
            if msg[0] == "init_error":
                raise RuntimeError(msg[2])
            _, r, bname = msg
            active_backends[r] = bname

        backend_summary = ",".join(f"gpu{gpu_ids[r]}={active_backends[r]}" for r in range(num_gpus))
        print(f"[eval] workers ready: {backend_summary}", flush=True)

        for seed, todo_list in pending_by_seed.items():
            t_seed = time.time()
            # Concatenate all uncached benchmarks for this seed into one batched generation wave
            combined_prompts: List[List[int]] = []
            slices: List[Tuple[str, str, int, str, int, int]] = []
            for metric_dir, data_name, _data_dir, dev_num, save_dir in todo_list:
                p_ids = bench_data[metric_dir][0]
                s_idx = len(combined_prompts)
                combined_prompts.extend(p_ids)
                e_idx = len(combined_prompts)
                slices.append((metric_dir, data_name, dev_num, save_dir, s_idx, e_idx))

            total_n = len(combined_prompts)
            # Round-robin sharding guarantees exact 50/50 load balance across every benchmark
            for r in range(num_gpus):
                shard_indices = list(range(r, total_n, num_gpus))
                shard_prompts = [combined_prompts[i] for i in shard_indices]
                task_queues[r].put(
                    {"seed": seed, "indices": shard_indices, "prompt_ids": shard_prompts}
                )

            all_texts = [""] * total_n
            all_lens = [0] * total_n
            worker_times = []
            for _ in range(num_gpus):
                msg = _poll_result(result_q, workers)
                if msg[0] == "error":
                    raise RuntimeError(msg[2])
                _, r, _s, idxs, texts, lens, w_elapsed = msg
                worker_times.append(f"gpu{gpu_ids[r]}:{w_elapsed:.1f}s")
                for i, t, l in zip(idxs, texts, lens):
                    all_texts[i] = t
                    all_lens[i] = l

            gen_elapsed = time.time() - t_seed
            t_score = time.time()
            for metric_dir, data_name, dev_num, save_dir, s_idx, e_idx in slices:
                os.makedirs(save_dir, exist_ok=True)
                _, query_strs, answers = bench_data[metric_dir]
                resp_raw = all_texts[s_idx:e_idx]
                resp_lens = all_lens[s_idx:e_idx]
                cleaned = [_clean_response(r) for r in resp_raw]

                with open(os.path.join(save_dir, "preds.txt"), "w", encoding="utf-8") as f:
                    for q, r in zip(query_strs, resp_raw):
                        f.write(q.replace("\n", "<n>") + "\t\t" + r.replace("\n", "<n>") + "\n")

                with open(os.path.join(save_dir, "answers.jsonl"), "w", encoding="utf-8") as f:
                    for text in cleaned:
                        f.write(json.dumps({"text": text}) + "\n")

                gen_res = compute_metrics_parallel(
                    cleaned, answers, workers=args.rouge_workers, score_python=args.score_python
                )
                mean_gen_length = float(np.mean(resp_lens)) if resp_lens else 0.0

                with open(os.path.join(save_dir, "args.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "model_path": args.model_path,
                            "ckpt_name": args.eval_tag,
                            "data_names": data_name,
                            "dev_num": dev_num,
                            "seed": seed,
                            "max_length": args.max_length,
                            "max_prompt_length": args.max_prompt_length,
                            "temperature": args.temperature,
                            "top_p": args.top_p,
                            "top_k": args.top_k,
                            "no_repeat_ngram_size": args.no_repeat_ngram_size,
                            "backend": backend_summary,
                            "num_gpus": num_gpus,
                        },
                        f,
                        indent=2,
                    )

                log_str = (
                    f"test | name: {data_name} | {gen_res} | lm_loss 0.0 | avg. gen lenth: {mean_gen_length}"
                )
                print(f"[seed={seed}] {log_str}", flush=True)
                with open(os.path.join(save_dir, "log.txt"), "a", encoding="utf-8") as f:
                    f.write(log_str + "\n")

            score_elapsed = time.time() - t_score
            tps = total_n / max(1e-6, gen_elapsed)
            print(
                f"[seed={seed}] {total_n} prompts done in {gen_elapsed:.1f}s ({tps:.1f} prompts/s; "
                f"{', '.join(worker_times)}) + ROUGE {score_elapsed:.1f}s",
                flush=True,
            )
    finally:
        for q in task_queues:
            try:
                q.put(None)
            except Exception:
                pass
        for p in workers:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()

    print(f"[eval] finished {args.eval_tag} in {time.time() - t_start:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
