#!/usr/bin/env python3
"""Stabilized round-robin Table 8 Computational Cost benchmark on Llama-3.1-8B (all 7 methods, 1 GPU).

Warm-up stabilizes GPU clock before timing; interleaved round-robin across all 7 methods eliminates
thermal/clock-drift bias between Base and steered methods.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from baselines.adasteer import AdaSteerSteerer
from baselines.cast import CastSteerer
from baselines.surgical import SurgicalSteerer
from selot.activations import format_prompts, load_model, tokenize
from selot.affine_map import AffineMap
from selot.steering import Steerer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ref-maps", required=True, help="Directory containing bundled RTX 6000 maps")
    p.add_argument("--selot-map", required=True)
    p.add_argument("--alphasteer-map", required=True)
    p.add_argument("--eval-file", default="data/eval/alpaca_eval.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--prompts-per-round", type=int, default=8)
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--new-tokens", type=int, default=128)
    args = p.parse_args()

    model, tok = load_model(args.model, "bfloat16", "cuda")
    dev = next(model.parameters()).device
    gpu_name = torch.cuda.get_device_name(0)

    alp = [json.loads(l) for l in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    n_total = args.rounds * args.prompts_per_round
    prompts = format_prompts(tok, [r["prompt"] for r in alp[: args.warmup + n_total]], True)
    warmup_batches = [tokenize(tok, [x], dev) for x in prompts[: args.warmup]]
    meas_batches = [tokenize(tok, [x], dev) for x in prompts[args.warmup : args.warmup + n_total]]

    ref = Path(args.ref_maps)
    selot_p = Path(args.selot_map)
    as_p = Path(args.alphasteer_map)

    specs = [
        ("Base",          None, 0.0),
        ("CAST",          ref / "cast_a0.75/map.pt", 1.0),
        ("JA",            ref / "ja/map.pt", 1.0),
        ("Surgical",      ref / "pareto_surgical_llama_a0.1_0.2_0.4/map.pt", 0.2),
        ("AdaSteer",      ref / "adasteer_cs0_tr-90_a0.75/map.pt", 0.75),
        ("AlphaSteer",    as_p, 0.5),
        ("SElOT (split)", selot_p, 0.6),
    ]

    def attach(kind, mp, alpha):
        if kind == "Base":
            return None
        if kind == "CAST":
            st = CastSteerer.load(
                model, mp, {"behavior_layers": [17, 18, 19, 20, 21, 22, 23, 24], "strength": 1.275}
            ).attach()
        elif kind == "Surgical":
            st = SurgicalSteerer.load(model, mp, {}).attach()
        elif kind == "AdaSteer":
            st = AdaSteerSteerer.load(model, mp, {"t_r": -90, "c_scale": 0}).attach()
        else:
            amap = AffineMap.load(mp)
            st = Steerer(model, amap, "alphasteer").attach()
        st.set_alpha(alpha)
        return st

    # 1) Full GPU clock & allocator warm-up
    print(f"[Cost] Warming up {gpu_name} ({args.warmup} x {args.new_tokens} tokens)...", flush=True)
    with torch.no_grad():
        for b in warmup_batches:
            model.generate(
                **b, do_sample=False, min_new_tokens=args.new_tokens,
                max_new_tokens=args.new_tokens, pad_token_id=tok.pad_token_id,
            )
    torch.cuda.synchronize()

    # 2) Measure peak VRAM cleanly per method + interleaved round-robin timing
    timings = {k: [] for k, _, _ in specs}
    peak_gb = {k: 0.0 for k, _, _ in specs}
    map_mb = {k: (0.0 if mp is None else mp.stat().st_size / (1024 * 1024)) for k, mp, _ in specs}

    for r_idx in range(args.rounds):
        chunk = meas_batches[r_idx * args.prompts_per_round : (r_idx + 1) * args.prompts_per_round]
        # Reverse order on odd rounds for complete symmetry
        order = specs if r_idx % 2 == 0 else list(reversed(specs))
        for kind, mp, alpha in order:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            st = attach(kind, mp, alpha)
            with torch.no_grad():
                # 1 micro-warmup per attach
                ctx0 = st.prompt(chunk[0]["input_ids"].shape[1], chunk[0]["attention_mask"]) if st else torch.no_grad()
                with ctx0:
                    model.generate(
                        **chunk[0], do_sample=False, min_new_tokens=8,
                        max_new_tokens=8, pad_token_id=tok.pad_token_id,
                    )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for b in chunk:
                    ctx = st.prompt(b["input_ids"].shape[1], b["attention_mask"]) if st else torch.no_grad()
                    with ctx:
                        model.generate(
                            **b, do_sample=False, min_new_tokens=args.new_tokens,
                            max_new_tokens=args.new_tokens, pad_token_id=tok.pad_token_id,
                        )
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                pgb = torch.cuda.max_memory_allocated() / (1024**3)
            if st is not None:
                st.detach()
                del st
            timings[kind].append((dt / len(chunk)) * 1000.0)
            peak_gb[kind] = max(peak_gb[kind], pgb)
        print(f"[Cost] Round {r_idx + 1}/{args.rounds} done", flush=True)

    base_ms = statistics.mean(timings["Base"])
    base_vram = peak_gb["Base"]
    rows = []
    for kind, _, alpha in specs:
        ms = statistics.mean(timings[kind])
        tok_s = (args.new_tokens * 1000.0) / ms
        ov_pct = ((ms - base_ms) / base_ms) * 100.0
        extra_mb = max(0.0, (peak_gb[kind] - base_vram) * 1024.0)
        row = {
            "method": kind,
            "alpha": alpha,
            "ms_per_prompt": round(ms, 1),
            "ms_std": round(statistics.stdev(timings[kind]), 1) if len(timings[kind]) > 1 else 0.0,
            "tok_per_s": round(tok_s, 1),
            "peak_vram_gb": round(peak_gb[kind], 3),
            "map_mb": round(map_mb[kind], 2),
            "overhead_pct": round(ov_pct, 2),
            "extra_vram_mb": round(extra_mb, 1),
            "gpu": gpu_name,
            "batch_size": 1,
            "n_prompts": n_total,
            "new_tokens": args.new_tokens,
        }
        rows.append(row)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    print("\n=== TABLE 8 COMPUTATIONAL COST (LLAMA-3.1-8B) ===", flush=True)
    print(json.dumps(rows, indent=2), flush=True)
    print("=== END TABLE 8 COST ===", flush=True)


if __name__ == "__main__":
    main()
