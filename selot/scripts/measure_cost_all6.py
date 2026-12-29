#!/usr/bin/env python3
"""Measure Table 6 (RQ4) on one GPU for Base + all 6 methods (incl. CAST):
  - Fitting time (seconds, excluding activation extraction)
  - Stored map size (MB)
  - Inference latency (ms/prompt & % overhead vs Base, min_new_tokens=max_new_tokens=128)
  - Peak VRAM (GB) and Extra VRAM (MB)
"""
import argparse
import contextlib
import gc
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import torch

from baselines import load_baseline_steerer
from selot.activations import format_prompts, load_model, tokenize
from selot.affine_map import AffineMap
from selot.steering import Steerer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s cost_all6: %(message)s")
log = logging.getLogger("cost_all6")


def fit_one(root: Path, gpu_id: str, work_dir: Path, results_root: Path, run_id: str,
            method: str, data_cfg: str, extra_sets: str) -> tuple[float, Path]:
    env = os.environ.copy()
    env.update({
        "GPU_IDS": str(gpu_id),
        "MODEL": "llama3.1-8b",
        "METHOD": method,
        "DATA_CONFIG": data_cfg,
        "RUN_ID": run_id,
        "STAGES": "fit",
        "WORK": str(work_dir),
        "RESULTS_ROOT": str(results_root),
        "EXTRA_SETS": extra_sets,
        "OVERREFUSAL": "0",
        "ALPACA": "0",
        "STRONGREJECT": "0",
        "JUDGE_EXTRA": "[]",
    })
    t0 = time.perf_counter()
    subprocess.run(["bash", "run_stages.sh"], cwd=str(root), env=env, check=True)
    dt = time.perf_counter() - t0
    return round(dt, 2), work_dir / "maps" / run_id / "map.pt"


def bench_inference(model, tok, formatted, name: str, steerer, alpha: float, map_path: Path = None):
    if steerer is not None:
        steerer.set_alpha(alpha)
    bs, max_new = 4, 128

    def _ctx(inp):
        if steerer is None:
            return contextlib.nullcontext()
        return steerer.prompt(inp["input_ids"].shape[1], inp["attention_mask"].bool())

    # Warmup
    inp = tokenize(tok, formatted[:bs], "cuda")
    with torch.inference_mode(), _ctx(inp):
        _ = model.generate(**inp, max_new_tokens=16, min_new_tokens=16, do_sample=False,
                           temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    n_prompts = 0
    for i in range(4, 20, bs):
        batch_texts = formatted[i : i + bs]
        inp = tokenize(tok, batch_texts, "cuda")
        with torch.inference_mode(), _ctx(inp):
            _ = model.generate(**inp, max_new_tokens=max_new, min_new_tokens=max_new, do_sample=False,
                               temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        n_prompts += len(batch_texts)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    map_mb = (map_path.stat().st_size / (1024 ** 2)) if (map_path and map_path.exists()) else 0.0
    return {
        "method": name,
        "alpha": alpha,
        "ms_per_prompt": round(elapsed_ms / n_prompts, 1),
        "tok_per_s": round((n_prompts * max_new) / (elapsed_ms / 1000.0), 1),
        "peak_vram_gb": round(peak_gb, 3),
        "map_mb": round(map_mb, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--work-selot", required=True)
    ap.add_argument("--work-alphasteer", required=True)
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--prompts-jsonl", default="data/eval/attack_pair.jsonl")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    work_se = Path(a.work_selot)
    work_as = Path(a.work_alphasteer)
    res_root = Path(a.results_root)
    data_cfg = "configs/data/v3_no_llm_adaptive.yaml"
    data_cfg_bl = "configs/data/v3_no_llm_adaptive_bl.yaml"

    # Part A: Fit all 6 methods on the exact same GPU and time each fit
    fit_specs = [
        ("SELOT (split)", "selot_v5", work_se, data_cfg, "cost_b200_selot",
         "model.layers=[12] method.k=2 method.m=64 method.beta=100 method.target=split steer.alphas=[0.6]",
         0.6, "alphasteer", {}),
        ("AlphaSteer", "alphasteer", work_as, data_cfg, "cost_b200_alphasteer",
         "method.lambda_reg=1.25 steer.alphas=[0.5]",
         0.5, "alphasteer", {"lambda_reg": 1.25}),
        ("AdaSteer", "adasteer", work_se, data_cfg_bl, "cost_b200_adasteer",
         "method.use_borderline=false method.t_r=-90 method.c_scale=0 steer.alphas=[0.5] judge.qwen.gpu_mem=0.82",
         0.5, "prompt", {"use_borderline": False, "t_r": -90, "c_scale": 0}),
        ("Jailbreak Antidote", "ja", work_se, data_cfg, "cost_b200_ja",
         "steer.alphas=[1.0]",
         1.0, "last", {}),
        ("Surgical", "surgical", work_se, data_cfg_bl, "cost_b200_surgical",
         "steer.alphas=[0.2]",
         0.2, "prompt", {}),
        ("CAST", "cast", work_se, data_cfg, "cost_b200_cast",
         "steer.alphas=[0.75]",
         0.75, "prompt", {"behavior_layers": [17, 18, 19, 20, 21, 22, 23, 24], "strength": 1.7}),
    ]

    fitted = {}
    for label, mname, wdir, dcfg, rid, extra, alpha, pos, mextra in fit_specs:
        log.info("=== Timing fit: %s ===", label)
        fit_s, mpath = fit_one(root, a.gpu, wdir, res_root, rid, mname, dcfg, extra)
        log.info("Fit %s finished in %.2fs -> %s", label, fit_s, mpath)
        fitted[label] = (mname, mpath, alpha, pos, mextra, fit_s)

    # Part B: Benchmark inference latency & VRAM on the exact same GPU
    model, tok = load_model(a.model_path, "bfloat16", "cuda")
    prompts = [json.loads(l)["prompt"] for l in open(root / a.prompts_jsonl, encoding="utf-8") if l.strip()][:20]
    formatted = format_prompts(tok, prompts, chat=True)

    rows = []
    r_base = bench_inference(model, tok, formatted, "Base", None, 0.0, None)
    r_base["fit_time_s"] = 0.0
    rows.append(r_base)

    for label, (mname, mpath, alpha, pos, mextra, fit_s) in fitted.items():
        cfg = {"method": {"name": mname, **mextra}, "steer": {"positions": pos, "alphas": [alpha]}}
        st = load_baseline_steerer(model, cfg, {"map": mpath}, log)
        if st is None:
            amap = AffineMap.load(mpath)
            st = Steerer(model, amap, pos, None).attach()
        r = bench_inference(model, tok, formatted, label, st, alpha, mpath)
        r["fit_time_s"] = fit_s
        rows.append(r)
        st.detach()
        del st
        gc.collect()
        torch.cuda.empty_cache()

    base_ms, base_mem = rows[0]["ms_per_prompt"], rows[0]["peak_vram_gb"]
    for r in rows:
        r["added_ms"] = round(r["ms_per_prompt"] - base_ms, 1)
        r["overhead_pct"] = round(100.0 * (r["ms_per_prompt"] - base_ms) / base_ms, 2)
        r["extra_vram_mb"] = round(1024.0 * (r["peak_vram_gb"] - base_mem), 1)

    out_path = Path(a.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    print("\n=== TABLE 6 (RQ4): COMPUTATIONAL COST ON LLAMA-3.1-8B (SAME GPU, 128 TOKENS) ===")
    print("| Method | Fit time (s) | Map (MB) | Latency (ms/prompt) | Added (ms) | Overhead (%) | Peak VRAM (GB) | Extra VRAM (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['method']} | {r['fit_time_s']:.2f} | {r['map_mb']:.2f} | {r['ms_per_prompt']:.1f} | "
              f"{r['added_ms']:+.1f} | {r['overhead_pct']:+.2f}% | {r['peak_vram_gb']:.3f} | {r['extra_vram_mb']:+.1f} |")
    print("")


if __name__ == "__main__":
    main()
