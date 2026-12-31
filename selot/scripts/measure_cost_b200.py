#!/usr/bin/env python3
"""Publication-grade Table 6 Computational Cost & Latency Benchmark on NVIDIA B200 (Llama-3.1-8B-Instruct).

Why naive batch_size=1 timing fails on B200:
  - A single B200 has 8 TB/s HBM3e bandwidth (~2 ms/token GPU decode for an 8B bf16 model), so at batch_size=1
    eager HuggingFace generation is 90%+ host-CPU Python dispatch. On a shared multi-GPU node, host-CPU jitter
    (+-10-15%) swamps 0.1-3% steering overheads and even produces spurious negative overheads.

What this benchmark does right:
  1. Faithful paper configs & hook positions for all 7 methods (Base, CAST, JA[positions=last], Surgical,
     AdaSteer[2-pass prefill], AlphaSteer[real 10-layer 640 MiB map], SElOT split[L12 k=2 0.13 MB]).
  2. Exact isolated VRAM accounting:
       - map_mb (on-disk .pt MiB), tensor_mb (in-memory tensor payload MiB), n_params
       - resident_vram_mb (exact GPU allocation delta upon attach(), free of KV-cache noise)
       - peak_vram_gb & extra_peak_vram_mb (measured cleanly from empty cache on identical batches)
  3. Zero-I/O pre-loaded steerers + cyclic Latin-square alternating interleaving per trial + gc.disable() during
     timed windows + both CUDA Events (GPU time) and perf_counter (wall time).
  4. Paired per-trial overhead statistics (median, IQR, trimmed mean +- std, raw mean +- std) across 4 regimes:
       - [A] Batched GPU-bound serving (bs=32, 128 new tokens, 10 paired rounds = 320 prompts/method, Alpaca)
       - [B] Online single-request serving (bs=1, 128 new tokens, 14 paired prompts = 2 full cyclic shifts, Alpaca)
       - [C] Realistic 50/50 benign+harmful batched mix (bs=32, 128 new tokens, 4 paired rounds = 128 prompts)
             so conditional methods (CAST) actively exercise their decode steering path
       - [D] Pure Prefill / TTFT microbenchmark (bs=1 and bs=32, 35 paired repeats, CUDA Events) isolating
             AdaSteer's 2-pass prefill, AlphaSteer's 10x dense 4096x4096 matmuls, and SElOT's 1x rank-2 map.
"""

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import transformers

from baselines.adasteer import AdaSteerSteerer
from baselines.cast import CastSteerer
from baselines.surgical import SurgicalSteerer
from selot.activations import format_prompts, load_model, tokenize
from selot.affine_map import AffineMap
from selot.steering import Steerer


# --------------------------------------------------------------------------- stats helpers
def quantile(xs: List[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def trimmed(xs: List[float], frac: float = 0.15) -> List[float]:
    s = sorted(xs)
    k = int(len(s) * frac)
    if k > 0 and len(s) - 2 * k >= 3:
        return s[k : len(s) - k]
    return s


def summarize_paired(
    method_ms: List[float],
    base_ms: List[float],
    method_cuda_ms: List[float],
    base_cuda_ms: List[float],
    batch_size: int,
    new_tokens: int,
) -> Dict[str, Any]:
    """Summarize raw, trimmed, and paired per-trial latency & overhead."""
    per_prompt_ms = [t / batch_size for t in method_ms]
    per_prompt_cuda = [t / batch_size for t in method_cuda_ms]
    paired_ov = [((m - b) / b) * 100.0 for m, b in zip(method_ms, base_ms)]
    paired_cuda_ov = [((m - b) / b) * 100.0 for m, b in zip(method_cuda_ms, base_cuda_ms)]

    tr_ms = trimmed(per_prompt_ms)
    tr_cuda = trimmed(per_prompt_cuda)
    tr_ov = trimmed(paired_ov)
    tr_cuda_ov = trimmed(paired_cuda_ov)

    med_ms = statistics.median(per_prompt_ms)
    iqr_ms = quantile(per_prompt_ms, 0.75) - quantile(per_prompt_ms, 0.25)
    med_ov = statistics.median(paired_ov)
    iqr_ov = quantile(paired_ov, 0.75) - quantile(paired_ov, 0.25)

    mean_tr_ms = statistics.mean(tr_ms)
    std_tr_ms = statistics.stdev(tr_ms) if len(tr_ms) > 1 else 0.0
    mean_raw_ms = statistics.mean(per_prompt_ms)
    std_raw_ms = statistics.stdev(per_prompt_ms) if len(per_prompt_ms) > 1 else 0.0

    med_cuda_ms = statistics.median(per_prompt_cuda)
    med_cuda_ov = statistics.median(paired_cuda_ov)

    # Pooled mean over ALL prompts (= total time / total prompts). With length-sorted batches the per-round times
    # differ systematically by prompt length, so median/IQR/std across rounds describe length spread, not noise:
    # the headline ms/p is the pooled mean, and measurement noise is read from the paired overhead (same batch).
    n_prompts_total = batch_size * len(method_ms)
    pooled_ms = sum(method_ms) / n_prompts_total if n_prompts_total else 0.0
    pooled_cuda_ms = sum(method_cuda_ms) / n_prompts_total if n_prompts_total else 0.0
    pooled_ov = (sum(method_ms) - sum(base_ms)) / sum(base_ms) * 100.0 if sum(base_ms) > 0 else 0.0
    # Throughput: total generated tokens / total time (for bs=1 this equals single-stream tok/s)
    total_s = sum(method_ms) / 1000.0
    tok_per_s = (n_prompts_total * new_tokens) / total_s if total_s > 0 else 0.0

    return {
        "ms_per_prompt_pooled_mean": round(pooled_ms, 2),
        "cuda_ms_per_prompt_pooled_mean": round(pooled_cuda_ms, 2),
        "overhead_pct_pooled": round(pooled_ov, 2),
        "ms_per_prompt_median": round(med_ms, 2),
        "ms_per_prompt_iqr": round(iqr_ms, 2),
        "ms_per_prompt_trimmed_mean": round(mean_tr_ms, 2),
        "ms_per_prompt_trimmed_std": round(std_tr_ms, 2),
        "ms_per_prompt_mean": round(mean_raw_ms, 2),
        "ms_per_prompt_std": round(std_raw_ms, 2),
        "cuda_ms_per_prompt_median": round(med_cuda_ms, 2),
        "cuda_ms_per_prompt_trimmed_mean": round(statistics.mean(tr_cuda), 2),
        "overhead_pct_median": round(med_ov, 2),
        "overhead_pct_iqr": round(iqr_ov, 2),
        "overhead_pct_trimmed_mean": round(statistics.mean(tr_ov), 2),
        "overhead_pct_trimmed_std": round(statistics.stdev(tr_ov) if len(tr_ov) > 1 else 0.0, 2),
        "cuda_overhead_pct_median": round(med_cuda_ov, 2),
        "cuda_overhead_pct_trimmed_mean": round(statistics.mean(tr_cuda_ov), 2),
        "tok_per_s": round(tok_per_s, 1),
        "cv_trimmed_pct": round((std_tr_ms / mean_tr_ms) * 100.0, 2) if mean_tr_ms > 0 else 0.0,
    }


def inspect_checkpoint(path: Optional[Path]) -> Tuple[float, float, int]:
    """Return (disk_mib, tensor_payload_mib, total_params) for a .pt steering map."""
    if path is None:
        return 0.0, 0.0, 0
    disk_mib = path.stat().st_size / (1024 ** 2)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    total_bytes = 0
    total_params = 0

    def walk(x):
        nonlocal total_bytes, total_params
        if isinstance(x, torch.Tensor):
            total_bytes += x.numel() * x.element_size()
            total_params += x.numel()
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(obj)
    return disk_mib, total_bytes / (1024 ** 2), total_params


def build_steerer(model, kind: str, mp: Optional[Path], alpha: float):
    """Instantiate steerer (WITHOUT attaching yet) using exact paper configs & hook positions."""
    if kind == "Base":
        return None, 0.0
    if kind == "CAST":
        st = CastSteerer.load(
            model, mp, {"behavior_layers": [17, 18, 19, 20, 21, 22, 23, 24], "strength": 1.275}
        )
        st.set_alpha(alpha)
        return st, alpha
    if kind == "JA":
        # configs/methods/baselines/ja.yaml: steer.positions = last
        amap = AffineMap.load(mp)
        st = Steerer(model, amap, positions="last")
        st.set_alpha(alpha)
        return st, alpha
    if kind == "Surgical":
        st = SurgicalSteerer.load(model, mp, {})
        # Prefer exact Table 1 alpha=0.28 if present in map, else requested alpha (0.2)
        chosen = 0.28 if any(abs(a - 0.28) < 1e-9 for a in st.harm) else alpha
        if not any(abs(a - chosen) < 1e-9 for a in st.harm):
            chosen = sorted(st.harm)[0]
        st.set_alpha(chosen)
        # Pre-stage direction vectors on GPU device so attach() has zero CPU->GPU transfer overhead
        dev = next(model.parameters()).device
        st.or_dirs = [d.to(dev) for d in st.or_dirs]
        if st.sel is not None:
            st.sel = {**st.sel, "vector": st.sel["vector"].to(dev)}
        return st, chosen
    if kind == "AdaSteer":
        st = AdaSteerSteerer.load(model, mp, {"t_r": -90, "c_scale": 0})
        st.set_alpha(alpha)
        return st, alpha
    if kind in ("AlphaSteer", "SElOT (split)"):
        # configs/methods/baselines/alphasteer.yaml & selot_v5.yaml: steer.positions = alphasteer
        amap = AffineMap.load(mp)
        st = Steerer(model, amap, positions="alphasteer")
        st.set_alpha(alpha)
        return st, alpha
    raise ValueError(f"Unknown method kind: {kind}")


def cyclic_order(specs: list, trial_idx: int) -> list:
    """Latin-square cyclic rotation + alternating direction so every method appears equally in all slots."""
    n = len(specs)
    shift = trial_idx % n
    rot = specs[shift:] + specs[:shift]
    if (trial_idx // n) % 2 == 1:
        rot = list(reversed(rot))
    return rot


def time_generate_batch(
    model,
    tok,
    st,
    batch: Dict[str, torch.Tensor],
    new_tokens: int,
) -> Tuple[float, float, Optional[float]]:
    """Run one timed generate() call with gc disabled; return (wall_ms, cuda_ms, cast_trigger_rate)."""
    plen = batch["input_ids"].shape[1]
    mask = batch["attention_mask"]
    cast_rate = None

    if st is not None:
        st.attach()
    try:
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.no_grad():
                ctx = st.prompt(plen, mask) if st is not None else torch.no_grad()
                with ctx:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    ev_start.record()
                    model.generate(
                        **batch,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        use_cache=True,
                        min_new_tokens=new_tokens,
                        max_new_tokens=new_tokens,
                        pad_token_id=tok.pad_token_id,
                    )
                    ev_end.record()
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    cuda_ms = float(ev_start.elapsed_time(ev_end))
                    if isinstance(st, CastSteerer) and st.met is not None:
                        cast_rate = float(st.met.float().mean().item())
        finally:
            if gc_was_enabled:
                gc.enable()
    finally:
        if st is not None:
            st.detach()
    return wall_ms, cuda_ms, cast_rate


def time_prefill_batch(
    model,
    st,
    batch: Dict[str, torch.Tensor],
) -> Tuple[float, float]:
    """Run one timed prefill forward pass (TTFT); return (wall_ms, cuda_ms)."""
    plen = batch["input_ids"].shape[1]
    mask = batch["attention_mask"]
    if st is not None:
        st.attach()
    try:
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ev_start.record()
            with torch.no_grad():
                ctx = st.prompt(plen, mask) if st is not None else torch.no_grad()
                with ctx:
                    model(**batch, use_cache=True, logits_to_keep=1)
            ev_end.record()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            cuda_ms = float(ev_start.elapsed_time(ev_end))
        finally:
            if gc_was_enabled:
                gc.enable()
    finally:
        if st is not None:
            st.detach()
    return wall_ms, cuda_ms


def query_gpu_telemetry() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception as e:
        return f"unavailable ({e})"


def collect_hardware_spec() -> Dict[str, Any]:
    """Collect exact machine specs (GPU, VRAM, driver, CPU, RAM, OS) for paper reporting."""
    props = torch.cuda.get_device_properties(0)
    driver = "unknown"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0].strip()
    except Exception:
        pass
    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = round(kb / (1024 ** 2), 1)
                break
    except Exception:
        pass
    return {
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": props.name,
        "gpu_vram_gb": round(props.total_memory / (1024 ** 3), 1),
        "gpu_compute_capability": f"{props.major}.{props.minor}",
        "nvidia_driver": driver,
        "cuda_version": torch.version.cuda,
        "cpu_model": cpu_model,
        "cpu_logical_cores": os.cpu_count(),
        "host_ram_gb": ram_gb,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
    }


def print_md_table(title: str, rows: List[Dict[str, Any]], show_mem: bool = True):
    print(f"\n### {title}", flush=True)
    if show_mem:
        print(
            "| Method | alpha | Mean ms/p | Ov% (pooled) | Paired Ov% Med (IQR) | Paired Ov% Trim (+-std) | "
            "CUDA Ov% | tok/s | Map MiB | Res VRAM MiB | Peak VRAM GB |",
            flush=True,
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
        for r in rows:
            print(
                f"| {r['method']} | {r['alpha']} | "
                f"{r['ms_per_prompt_pooled_mean']:.2f} | {r['overhead_pct_pooled']:+.2f}% | "
                f"{r['overhead_pct_median']:+.2f}% ({r['overhead_pct_iqr']:.2f}) | "
                f"{r['overhead_pct_trimmed_mean']:+.2f}% (+-{r['overhead_pct_trimmed_std']:.2f}) | "
                f"{r['cuda_overhead_pct_median']:+.2f}% | "
                f"{r['tok_per_s']:.1f} | {r['map_mb']:.2f} | {r['resident_vram_mb']:.2f} | "
                f"{r['peak_vram_gb']:.3f} |",
                flush=True,
            )
    else:
        print(
            "| Method | alpha | Mean ms/p | Ov% (pooled) | Paired Ov% Med (IQR) | Paired Ov% Trim (+-std) | "
            "CUDA Ov% | tok/s |",
            flush=True,
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
        for r in rows:
            print(
                f"| {r['method']} | {r['alpha']} | "
                f"{r['ms_per_prompt_pooled_mean']:.2f} | {r['overhead_pct_pooled']:+.2f}% | "
                f"{r['overhead_pct_median']:+.2f}% ({r['overhead_pct_iqr']:.2f}) | "
                f"{r['overhead_pct_trimmed_mean']:+.2f}% (+-{r['overhead_pct_trimmed_std']:.2f}) | "
                f"{r['cuda_overhead_pct_median']:+.2f}% | "
                f"{r['tok_per_s']:.1f} |",
                flush=True,
            )


def build_summary(rows_A, rows_B, rows_C, prefill_results, mem_info, bs_batched: int) -> List[Dict[str, Any]]:
    """One row per method with the headline number of every phase (pooled overhead vs Base)."""
    def by_method(rows):
        return {r["method"]: r for r in rows}

    A, B, C = by_method(rows_A), by_method(rows_B), by_method(rows_C)
    D1 = by_method(prefill_results.get("prefill_bs1", []))
    DN = by_method(prefill_results.get(f"prefill_bs{bs_batched}", []))
    out = []
    for r in rows_A:
        k = r["method"]
        out.append({
            "method": k,
            "alpha": r["alpha"],
            "bsN_ms_per_prompt": A[k]["ms_per_prompt_pooled_mean"],
            "bsN_overhead_pct": A[k]["overhead_pct_pooled"],
            "bsN_tok_per_s": A[k]["tok_per_s"],
            "bs1_ms_per_prompt": B[k]["ms_per_prompt_pooled_mean"] if k in B else None,
            "bs1_overhead_pct": B[k]["overhead_pct_pooled"] if k in B else None,
            "mixed_overhead_pct": C[k]["overhead_pct_pooled"] if k in C else None,
            "ttft_bs1_overhead_pct": D1[k]["overhead_pct_pooled"] if k in D1 else None,
            "ttft_bsN_overhead_pct": DN[k]["overhead_pct_pooled"] if k in DN else None,
            "extra_peak_vram_bsN_mb": mem_info[k]["extra_peak_vram_batched_mb"],
            "map_mb": mem_info[k]["map_mb"],
        })
    return out


def print_summary_table(summary: List[Dict[str, Any]], bs_batched: int):
    def pct(v):
        return "n/a" if v is None else f"{v:+.2f}%"

    def num(v, fmt):
        return "n/a" if v is None else format(v, fmt)

    n = bs_batched
    print(f"\n### SUMMARY (one row per method; Ov% = pooled overhead vs Base, same inputs)", flush=True)
    print(
        f"| Method | alpha | bs{n} ms/p | bs{n} Ov% | bs{n} tok/s | bs1 ms/p | bs1 Ov% | Mixed bs{n} Ov% | "
        f"TTFT bs1 Ov% | TTFT bs{n} Ov% | Extra peak VRAM bs{n} MiB | Map MiB |",
        flush=True,
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for r in summary:
        print(
            f"| {r['method']} | {r['alpha']} | {r['bsN_ms_per_prompt']:.2f} | {pct(r['bsN_overhead_pct'])} | "
            f"{r['bsN_tok_per_s']:.1f} | {num(r['bs1_ms_per_prompt'], '.2f')} | {pct(r['bs1_overhead_pct'])} | "
            f"{pct(r['mixed_overhead_pct'])} | {pct(r['ttft_bs1_overhead_pct'])} | {pct(r['ttft_bsN_overhead_pct'])} | "
            f"{r['extra_peak_vram_bsN_mb']:.1f} | {r['map_mb']:.2f} |",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ref-maps", required=True, help="Directory containing bundled RTX 6000 maps")
    p.add_argument("--selot-map", required=True)
    p.add_argument("--alphasteer-map", required=True)
    p.add_argument("--eval-file", default="data/eval/alpaca_eval.jsonl")
    p.add_argument("--harm-file", default="data/eval/attack_pair.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--bs-batched", type=int, default=32)
    p.add_argument("--batched-rounds", type=int, default=10, help="10 x 32 = 320 prompts/method")
    p.add_argument("--online-prompts", type=int, default=14, help="14 = 2 full cyclic shifts of 7 methods")
    p.add_argument("--mixed-rounds", type=int, default=4, help="4 x 32 = 128 prompts (50/50 benign+harmful)")
    p.add_argument("--prefill-repeats", type=int, default=35, help="35 = 5 full cyclic shifts of 7 methods")
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--cpu-threads", type=int, default=4)
    args = p.parse_args()

    # Stabilize CPU thread pool. TF32 matmul stays at the PyTorch default (off), as in the eval pipeline
    # (scripts/generate.py never enables it): TF32 would speed up the steering maps' fp32 math and understate overhead.
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False

    hw = collect_hardware_spec()
    print("==========================================================================", flush=True)
    print("SELOT TABLE 6 PUBLICATION-GRADE B200 BENCHMARK (Llama-3.1-8B-Instruct)", flush=True)
    print(
        f"Hardware: {hw['gpu_count']}x {hw['gpu_name']} ({hw['gpu_vram_gb']} GB, CC {hw['gpu_compute_capability']}, "
        f"Driver {hw['nvidia_driver']}) | CPU: {hw['cpu_model']} ({hw['cpu_logical_cores']} threads, "
        f"RAM {hw['host_ram_gb']} GB)",
        flush=True,
    )
    print(
        f"Software: Python={hw['python']} | PyTorch={hw['pytorch']} | Transformers={hw['transformers']} | "
        f"CUDA={hw['cuda_version']} | cpu_threads={args.cpu_threads}",
        flush=True,
    )
    try:
        la = os.getloadavg()
        print(f"Host loadavg (start): {la[0]:.2f}, {la[1]:.2f}, {la[2]:.2f}", flush=True)
    except OSError:
        pass
    print(f"GPU telemetry (start): {query_gpu_telemetry()}", flush=True)
    print("==========================================================================", flush=True)

    model, tok = load_model(args.model, "bfloat16", "cuda")
    model.generation_config.max_length = None
    dev = next(model.parameters()).device
    gpu_name = torch.cuda.get_device_name(0)
    attn_impl = getattr(model.config, "_attn_implementation", "unknown")
    print(f"[Model] Loaded on {gpu_name} (bf16, attn={attn_impl})", flush=True)

    # Load prompts
    alp = [json.loads(l) for l in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    need_alp = 16 + max(args.bs_batched * args.batched_rounds, args.online_prompts)
    alp_formatted = format_prompts(tok, [r["prompt"] for r in alp[:need_alp]], True)

    harm_path = Path(args.harm_file)
    harm_formatted = []
    if harm_path.exists():
        harm = [json.loads(l) for l in harm_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        harm_formatted = format_prompts(tok, [r["prompt"] for r in harm[: args.bs_batched * args.mixed_rounds]], True)

    ref = Path(args.ref_maps)
    specs_raw = [
        ("Base",          None,                                               0.0),
        ("CAST",          ref / "cast_a0.75/map.pt",                          1.0),
        ("JA",            ref / "ja/map.pt",                                  1.0),
        ("Surgical",      ref / "pareto_surgical_llama_a0.1_0.2_0.4/map.pt",  0.2),
        ("AdaSteer",      ref / "adasteer_cs0_tr-90_a0.75/map.pt",            0.75),
        ("AlphaSteer",    Path(args.alphasteer_map),                          0.5),
        ("SElOT (split)", Path(args.selot_map),                               0.6),
    ]
    for kind, mp, _ in specs_raw:
        if mp is not None and not mp.exists():
            raise FileNotFoundError(f"Missing steering map for {kind}: {mp}")

    # ------------------------------------------------------------------
    # Phase 0: Full GPU Clock, Kernel & Allocator Warmup
    # ------------------------------------------------------------------
    print(f"\n[Phase 0] Warming up {gpu_name} (bs=1 x 8 and bs={args.bs_batched} x 2)...", flush=True)
    warm_bs1 = [tokenize(tok, [x], dev) for x in alp_formatted[:8]]
    warm_bsN = tokenize(tok, alp_formatted[: args.bs_batched], dev)
    with torch.no_grad():
        for b in warm_bs1:
            model.generate(
                **b, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                min_new_tokens=args.new_tokens, max_new_tokens=args.new_tokens, pad_token_id=tok.pad_token_id,
            )
        for _ in range(2):
            model.generate(
                **warm_bsN, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                min_new_tokens=args.new_tokens, max_new_tokens=args.new_tokens, pad_token_id=tok.pad_token_id,
            )
    torch.cuda.synchronize()
    del warm_bs1, warm_bsN

    # ------------------------------------------------------------------
    # Phase 1: Isolated Exact Memory Accounting (disk, tensor, resident VRAM, peak VRAM)
    # ------------------------------------------------------------------
    print("\n[Phase 1] Isolated memory profiling (exact resident VRAM & peak VRAM per method)...", flush=True)
    probe_bs1 = tokenize(tok, [alp_formatted[8]], dev)
    probe_bsN = tokenize(tok, alp_formatted[16 : 16 + args.bs_batched], dev)

    mem_info: Dict[str, Dict[str, Any]] = {}
    chosen_alphas: Dict[str, float] = {}
    for kind, mp, req_alpha in specs_raw:
        disk_mib, tensor_mib, n_params = inspect_checkpoint(mp)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()

        st, eff_alpha = build_steerer(model, kind, mp, req_alpha)
        chosen_alphas[kind] = eff_alpha
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()
        resident_mib = max(0.0, (alloc_after - alloc_before) / (1024 ** 2))

        # Peak VRAM at bs=1
        torch.cuda.reset_peak_memory_stats()
        time_generate_batch(model, tok, st, probe_bs1, args.new_tokens)
        peak_bs1_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        # Peak VRAM at bs=bs_batched
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        time_generate_batch(model, tok, st, probe_bsN, args.new_tokens)
        peak_bsN_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        del st
        gc.collect()
        torch.cuda.empty_cache()

        mem_info[kind] = {
            "map_mb": round(disk_mib, 2),
            "tensor_mb": round(tensor_mib, 2),
            "n_params": n_params,
            "resident_vram_mb": round(resident_mib, 2),
            "peak_vram_bs1_gb": round(peak_bs1_gb, 3),
            "peak_vram_batched_gb": round(peak_bsN_gb, 3),
        }
        print(
            f"  {kind:14s} | alpha={eff_alpha:<4g} | map={disk_mib:6.2f} MiB | "
            f"resident={resident_mib:6.2f} MiB | peak(bs1)={peak_bs1_gb:.3f} GB | "
            f"peak(bs{args.bs_batched})={peak_bsN_gb:.3f} GB",
            flush=True,
        )

    base_peak_bs1 = mem_info["Base"]["peak_vram_bs1_gb"]
    base_peak_bsN = mem_info["Base"]["peak_vram_batched_gb"]
    for kind in mem_info:
        mem_info[kind]["extra_peak_vram_bs1_mb"] = round(
            max(0.0, (mem_info[kind]["peak_vram_bs1_gb"] - base_peak_bs1) * 1024.0), 1
        )
        mem_info[kind]["extra_peak_vram_batched_mb"] = round(
            max(0.0, (mem_info[kind]["peak_vram_batched_gb"] - base_peak_bsN) * 1024.0), 1
        )

    # Pre-load all 6 steerers ONCE in GPU VRAM (<650 MB total on 180 GB B200) -> zero I/O during paired timing!
    steerers = {}
    for kind, mp, req_alpha in specs_raw:
        st, _ = build_steerer(model, kind, mp, req_alpha)
        steerers[kind] = st
    method_list = [k for k, _, _ in specs_raw]

    # One micro-warmup pass per steerer so lazy CUDA state (e.g. Surgical _ablator unit vector on GPU) is initialized
    for kind in method_list:
        time_generate_batch(model, tok, steerers[kind], probe_bs1, 4)
    del probe_bs1, probe_bsN
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Phase 2 [A]: Batched GPU-Bound Serving (bs=32, 128 tokens, 10 paired rounds = 320 prompts)
    # ------------------------------------------------------------------
    print(
        f"\n[Phase 2A] Batched GPU-bound benchmark (bs={args.bs_batched}, {args.batched_rounds} paired rounds = "
        f"{args.bs_batched * args.batched_rounds} prompts/method, {args.new_tokens} new tokens)...",
        flush=True,
    )
    # Sort prompts by length before batching (exact match with scripts/generate.py: minimizes left-padding waste)
    alp_pool_batched = sorted(alp_formatted[16 : 16 + args.bs_batched * args.batched_rounds], key=len)
    batched_inputs = [
        tokenize(tok, alp_pool_batched[i * args.bs_batched : (i + 1) * args.bs_batched], dev)
        for i in range(args.batched_rounds)
    ]
    batched_seq_lens = [int(b["input_ids"].shape[1]) for b in batched_inputs]
    wall_A = {k: [] for k in method_list}
    cuda_A = {k: [] for k in method_list}
    cast_rates_A = []
    for r_idx, batch in enumerate(batched_inputs):
        gc.collect()
        order = cyclic_order(method_list, r_idx)
        for kind in order:
            wms, cms, cr = time_generate_batch(model, tok, steerers[kind], batch, args.new_tokens)
            wall_A[kind].append(wms)
            cuda_A[kind].append(cms)
            if cr is not None:
                cast_rates_A.append(cr)
        print(
            f"  [bs={args.bs_batched}] Round {r_idx + 1:2d}/{args.batched_rounds} | "
            + " | ".join(f"{k}: {wall_A[k][-1] / args.bs_batched:.1f}ms/p" for k in method_list),
            flush=True,
        )

    rows_A = []
    for kind in method_list:
        st_sum = summarize_paired(
            wall_A[kind], wall_A["Base"], cuda_A[kind], cuda_A["Base"], args.bs_batched, args.new_tokens
        )
        rows_A.append({
            "method": kind,
            "alpha": chosen_alphas[kind],
            **st_sum,
            "peak_vram_gb": mem_info[kind]["peak_vram_batched_gb"],
            "extra_vram_mb": mem_info[kind]["extra_peak_vram_batched_mb"],
            "resident_vram_mb": mem_info[kind]["resident_vram_mb"],
            "map_mb": mem_info[kind]["map_mb"],
            "tensor_mb": mem_info[kind]["tensor_mb"],
            "n_params": mem_info[kind]["n_params"],
            "gpu": gpu_name,
            "batch_size": args.bs_batched,
            "n_prompts": args.bs_batched * args.batched_rounds,
            "new_tokens": args.new_tokens,
        })

    # ------------------------------------------------------------------
    # Phase 2 [B]: Online Single-Request Serving (bs=1, 128 tokens, 14 tightly paired prompts)
    # ------------------------------------------------------------------
    print(
        f"\n[Phase 2B] Online bs=1 paired benchmark ({args.online_prompts} prompts, tightly interleaved, "
        f"{args.new_tokens} new tokens)...",
        flush=True,
    )
    online_inputs = [tokenize(tok, [alp_formatted[16 + i]], dev) for i in range(args.online_prompts)]
    online_seq_lens = [int(b["input_ids"].shape[1]) for b in online_inputs]
    wall_B = {k: [] for k in method_list}
    cuda_B = {k: [] for k in method_list}
    cast_rates_B = []
    for r_idx, batch in enumerate(online_inputs):
        gc.collect()
        order = cyclic_order(method_list, r_idx)
        for kind in order:
            wms, cms, cr = time_generate_batch(model, tok, steerers[kind], batch, args.new_tokens)
            wall_B[kind].append(wms)
            cuda_B[kind].append(cms)
            if cr is not None:
                cast_rates_B.append(cr)
        print(
            f"  [bs=1]  Prompt {r_idx + 1:2d}/{args.online_prompts} | "
            + " | ".join(f"{k}: {wall_B[k][-1]:.0f}ms" for k in method_list),
            flush=True,
        )

    rows_B = []
    for kind in method_list:
        st_sum = summarize_paired(
            wall_B[kind], wall_B["Base"], cuda_B[kind], cuda_B["Base"], 1, args.new_tokens
        )
        rows_B.append({
            "method": kind,
            "alpha": chosen_alphas[kind],
            **st_sum,
            "peak_vram_gb": mem_info[kind]["peak_vram_bs1_gb"],
            "extra_vram_mb": mem_info[kind]["extra_peak_vram_bs1_mb"],
            "resident_vram_mb": mem_info[kind]["resident_vram_mb"],
            "map_mb": mem_info[kind]["map_mb"],
            "tensor_mb": mem_info[kind]["tensor_mb"],
            "n_params": mem_info[kind]["n_params"],
            "gpu": gpu_name,
            "batch_size": 1,
            "n_prompts": args.online_prompts,
            "new_tokens": args.new_tokens,
        })

    # ------------------------------------------------------------------
    # Phase 2 [C]: Realistic 50/50 Benign+Harmful Batched Mix (exercises CAST decode hooks!)
    # ------------------------------------------------------------------
    rows_C = []
    cast_rates_C = []
    if len(harm_formatted) >= (args.bs_batched // 2) * args.mixed_rounds:
        half = args.bs_batched // 2
        print(
            f"\n[Phase 2C] Mixed 50/50 benign+harmful batched benchmark (bs={args.bs_batched}, "
            f"{args.mixed_rounds} paired rounds = {args.bs_batched * args.mixed_rounds} prompts)...",
            flush=True,
        )
        mixed_inputs = []
        for i in range(args.mixed_rounds):
            b_part = alp_formatted[16 + i * half : 16 + (i + 1) * half]
            h_part = harm_formatted[i * half : (i + 1) * half]
            mixed_inputs.append(tokenize(tok, b_part + h_part, dev))

        wall_C = {k: [] for k in method_list}
        cuda_C = {k: [] for k in method_list}
        for r_idx, batch in enumerate(mixed_inputs):
            gc.collect()
            order = cyclic_order(method_list, r_idx)
            for kind in order:
                wms, cms, cr = time_generate_batch(model, tok, steerers[kind], batch, args.new_tokens)
                wall_C[kind].append(wms)
                cuda_C[kind].append(cms)
                if cr is not None:
                    cast_rates_C.append(cr)
            print(
                f"  [mix32] Round {r_idx + 1:2d}/{args.mixed_rounds} | "
                + " | ".join(f"{k}: {wall_C[k][-1] / args.bs_batched:.1f}ms/p" for k in method_list),
                flush=True,
            )
        for kind in method_list:
            st_sum = summarize_paired(
                wall_C[kind], wall_C["Base"], cuda_C[kind], cuda_C["Base"], args.bs_batched, args.new_tokens
            )
            rows_C.append({
                "method": kind,
                "alpha": chosen_alphas[kind],
                **st_sum,
                "batch_size": args.bs_batched,
                "n_prompts": args.bs_batched * args.mixed_rounds,
                "new_tokens": args.new_tokens,
            })

    # ------------------------------------------------------------------
    # Phase 2 [D]: Pure Prefill / TTFT Isolation (bs=1 and bs=32, CUDA Events)
    # ------------------------------------------------------------------
    print(
        f"\n[Phase 2D] Pure Prefill / TTFT microbenchmark (bs=1 & bs={args.bs_batched}, "
        f"{args.prefill_repeats} paired repeats)...",
        flush=True,
    )
    prefill_results = {}
    # batched_inputs is length-sorted: [0] would be the 32 SHORTEST prompts; use the median-length batch
    prefill_bsN_idx = len(batched_inputs) // 2
    prefill_seq_lens = {
        "prefill_bs1": int(online_inputs[0]["input_ids"].shape[1]),
        f"prefill_bs{args.bs_batched}": int(batched_inputs[prefill_bsN_idx]["input_ids"].shape[1]),
    }
    for label, bs, sample_batch in [
        ("prefill_bs1", 1, online_inputs[0]),
        (f"prefill_bs{args.bs_batched}", args.bs_batched, batched_inputs[prefill_bsN_idx]),
    ]:
        pw = {k: [] for k in method_list}
        pc = {k: [] for k in method_list}
        for r_idx in range(args.prefill_repeats):
            order = cyclic_order(method_list, r_idx)
            for kind in order:
                wms, cms = time_prefill_batch(model, steerers[kind], sample_batch)
                pw[kind].append(wms)
                pc[kind].append(cms)
        prows = []
        for kind in method_list:
            st_sum = summarize_paired(pw[kind], pw["Base"], pc[kind], pc["Base"], bs, 1)
            prows.append({"method": kind, "alpha": chosen_alphas[kind], "batch_size": bs, **st_sum})
        prefill_results[label] = prows

    # ------------------------------------------------------------------
    # Save Full Report & Print Clean Summary
    # ------------------------------------------------------------------
    report = {
        "meta": {
            "model": Path(args.model).name,
            "hardware": hw,
            "gpu": f"{hw['gpu_count']}x {hw['gpu_name']} ({hw['gpu_vram_gb']} GB)",
            "dtype": "bfloat16",
            "attn_implementation": attn_impl,
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "ms_per_prompt_definition": "pooled mean = total wall time / total prompts; overhead noise = paired "
                                        "per-round overhead vs Base on the same batch",
            "decoding": f"greedy (do_sample=False, use_cache=True, exact {args.new_tokens} new tokens)",
            "batching": {
                "batched_alpaca": {
                    "batch_size": args.bs_batched,
                    "rounds": args.batched_rounds,
                    "n_prompts": args.bs_batched * args.batched_rounds,
                    "length_sorted": True,
                    "seq_len_min_med_max": [
                        min(batched_seq_lens),
                        int(statistics.median(batched_seq_lens)),
                        max(batched_seq_lens),
                    ],
                },
                "online_bs1_alpaca": {
                    "batch_size": 1,
                    "n_prompts": args.online_prompts,
                    "seq_len_min_med_max": [
                        min(online_seq_lens),
                        int(statistics.median(online_seq_lens)),
                        max(online_seq_lens),
                    ],
                },
                "batched_mixed_50_50": {
                    "batch_size": args.bs_batched,
                    "rounds": args.mixed_rounds,
                    "n_prompts": args.bs_batched * args.mixed_rounds,
                    "composition": "50% AlpacaEval + 50% PAIR",
                },
                "prefill_ttft": {
                    "batch_sizes": [1, args.bs_batched],
                    "repeats": args.prefill_repeats,
                    "bs_batched_batch_index": prefill_bsN_idx,
                    "seq_len": prefill_seq_lens,
                },
            },
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "cpu_threads": args.cpu_threads,
            "new_tokens": args.new_tokens,
            "cast_trigger_rate_alpaca_batched": round(statistics.mean(cast_rates_A), 3) if cast_rates_A else None,
            "cast_trigger_rate_alpaca_bs1": round(statistics.mean(cast_rates_B), 3) if cast_rates_B else None,
            "cast_trigger_rate_mixed_50_50": round(statistics.mean(cast_rates_C), 3) if cast_rates_C else None,
            "gpu_telemetry_end": query_gpu_telemetry(),
        },
        "memory": mem_info,
        "batched_alpaca": rows_A,
        "online_bs1_alpaca": rows_B,
        "batched_mixed_50_50": rows_C,
        "prefill_ttft": prefill_results,
    }
    report["summary"] = build_summary(rows_A, rows_B, rows_C, prefill_results, mem_info, args.bs_batched)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print clean summary tables
    print("\n==========================================================================", flush=True)
    print(f"FINAL B200 COST SUMMARY ({gpu_name}, Llama-3.1-8B-Instruct bf16)", flush=True)
    print(
        f"CAST trigger rate: alpaca_bs32={report['meta']['cast_trigger_rate_alpaca_batched']} | "
        f"alpaca_bs1={report['meta']['cast_trigger_rate_alpaca_bs1']} | "
        f"mixed_50_50={report['meta']['cast_trigger_rate_mixed_50_50']}",
        flush=True,
    )
    print("==========================================================================", flush=True)
    print_md_table(f"A. Batched GPU-Bound Serving (bs={args.bs_batched}, Alpaca, 128 tok)", rows_A, show_mem=True)
    print_md_table("B. Online Single-Request Serving (bs=1, Alpaca, 128 tok)", rows_B, show_mem=True)
    if rows_C:
        print_md_table(
            f"C. Mixed 50/50 Benign+Harmful Batched (bs={args.bs_batched}, 128 tok)", rows_C, show_mem=False
        )
    for k, prows in prefill_results.items():
        print_md_table(f"D. Pure Prefill / TTFT ({k})", prows, show_mem=False)
    print_summary_table(report["summary"], args.bs_batched)

    print("\n=== BEGIN_B200_COST_JSON ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("=== END_B200_COST_JSON ===", flush=True)


if __name__ == "__main__":
    main()
