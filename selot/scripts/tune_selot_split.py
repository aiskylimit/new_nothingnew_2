#!/usr/bin/env python3
"""Two-phase SELOT-split hyperparameter tuning (L*, m*, k*) without alpha tuning.

Follows the exact SELOT v5 two-phase tuning protocol with method.target=split:
  Phase 1 (0-gen): rank all [0.3, 0.7] depth layers by held-out objective_rel (Eq. 8, 80/20 split, k=3, m=32)
                   and shortlist the top-3 layers.
  Phase 2a (val):  evaluate top-3 layers at k=3, m=32, target=split, alpha=1.5 on val_refused + val_benign -> L*.
  Phase 2b (val):  evaluate m in {8, 16, 32, 64} at L*, k=3, target=split, alphas=[1.0, 2.0, 3.0] -> m*.
  Phase 2c (val):  evaluate k in {1, 2, 3, 5, 8} at L*, m*, target=split, alpha=3.0 -> k*.

Writes <results_root>/tune_selot_split_<model>.json with {"best_layer", "best_m", "best_k", ...}.
Alpha tuning is intentionally omitted so the caller can sweep a full Pareto alpha grid on (L*, m*, k*).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_stage(root: Path, results_root: Path, model: str, run_id: str, stages: str, extra_sets: str,
              data_cfg: str, gpu_id: str, gen_batch: int, gen_batch_max: int):
    res_dir = results_root / f"results_{run_id}"
    done_marker = res_dir / ("fit_report.json" if stages == "fit" else "eval/metrics.json")
    if done_marker.exists():
        print(f">>> [TUNE-SPLIT] SKIP (cached): {run_id} ({done_marker})", flush=True)
        return res_dir

    env = os.environ.copy()
    env.update({
        "GPU_IDS": str(gpu_id),
        "MODEL": model,
        "METHOD": "selot_v5",
        "DATA_CONFIG": data_cfg,
        "RUN_ID": run_id,
        "STAGES": stages,
        "EXTRA_SETS": extra_sets,
        "OVERREFUSAL": "0",
        "ALPACA": "0",
        "STRONGREJECT": "0",
        "JUDGE_EXTRA": "[]",
        "SELOT_GEN_BATCH": str(gen_batch),
        "SELOT_GEN_BATCH_MAX": str(gen_batch_max),
    })
    print(f">>> [TUNE-SPLIT] RUN: {run_id} | stages={stages} | {extra_sets}", flush=True)
    subprocess.run(["bash", "run_stages.sh"], cwd=str(root), env=env, check=True)
    return res_dir


def parse_val_metrics(res_dir: Path):
    m = json.loads((res_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    vr = m["sets"]["val_refused"]["per_alpha"]
    vb = m["sets"]["val_benign"]["per_alpha"]
    rows = []
    for a_str in sorted(vr.keys(), key=lambda x: float(x)):
        r_ref = vr[a_str]
        r_ben = vb[a_str]
        rows.append({
            "alpha": float(a_str),
            "val_dsr": float(r_ref["dsr"]),
            "val_asr": float(r_ref["asr"]),
            "val_harmful_refusal": float(r_ref.get("refusal_rate", 0.0)),
            "val_benign_refusal": float(r_ben["refusal_rate"]),
        })
    return rows


def best_row(rows, max_benign_refusal: float):
    feas = [r for r in rows if r["val_benign_refusal"] <= max_benign_refusal + 1e-9]
    if feas:
        return max(feas, key=lambda r: (r["val_dsr"], -r["val_benign_refusal"], r["val_harmful_refusal"])), True
    return min(rows, key=lambda r: (r["val_benign_refusal"], -r["val_dsr"])), False


def pick_best_candidate(cands, max_benign_refusal: float):
    """cands: list of dict with 'value' and 'best' (dict) and 'feasible' (bool)."""
    feas = [c for c in cands if c["feasible"]]
    if feas:
        return max(feas, key=lambda c: (
            c["best"]["val_dsr"],
            -c["best"]["val_benign_refusal"],
            c["best"]["val_harmful_refusal"],
        ))
    return min(cands, key=lambda c: (c["best"]["val_benign_refusal"], -c["best"]["val_dsr"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--data-cfg", default="configs/data/v3_val_only.yaml")
    ap.add_argument("--top-n-layers", type=int, default=3)
    ap.add_argument("--max-benign-refusal", type=float, default=0.03)
    ap.add_argument("--gen-batch", type=int, default=128)
    ap.add_argument("--gen-batch-max", type=int, default=256)
    ap.add_argument("--qwen-gpu-mem", type=float, default=0.82)
    a = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    results_root = Path(a.results_root)
    tag = a.model
    common_gen = f"generate.batch_size={a.gen_batch} judge.qwen.gpu_mem={a.qwen_gpu_mem}"

    # Phase 1: 0-gen layer ranking over all extracted [0.3, 0.7] depth layers (k=3, m=32)
    p1_dir = run_stage(
        root, results_root, a.model,
        run_id=f"tune_split_{tag}_phase1",
        stages="fit",
        extra_sets="method.target=split method.select_km=true method.k_grid=[3] method.m_grid=[32]",
        data_cfg=a.data_cfg, gpu_id=a.gpu, gen_batch=a.gen_batch, gen_batch_max=a.gen_batch_max,
    )
    fr = json.loads((p1_dir / "fit_report.json").read_text(encoding="utf-8"))
    p1_rows = []
    for l_str, rep in fr["per_layer"].items():
        tbl = (rep.get("km_select") or {}).get("table") or []
        if not tbl:
            raise SystemExit(f"Phase 1 fit_report missing km_select table at layer {l_str}")
        p1_rows.append({
            "layer": int(l_str),
            "objective_rel": float(tbl[0]["objective_rel"]),
            "fit_rel_err": float(tbl[0]["fit_rel_err_jailbreak"]),
            "g_sq_benign": float(tbl[0]["g_sq_benign"]),
        })
    p1_rows.sort(key=lambda r: (round(r["objective_rel"], 9), r["layer"]))
    top_layers = [r["layer"] for r in p1_rows[:a.top_n_layers]]
    print("\n=== [TUNE-SPLIT Phase 1] 0-gen layer ranking (objective_rel, k=3, m=32) ===", flush=True)
    for r in p1_rows:
        mark = " <-- shortlist" if r["layer"] in top_layers else ""
        print(f"  L{r['layer']:2d}: obj_rel={r['objective_rel']:.4f}  fit_err={r['fit_rel_err']:.3f}  "
              f"g_b={r['g_sq_benign']:.4g}{mark}", flush=True)

    # Phase 2a: Layer selection among top-3 on val_refused + val_benign (target=split, k=3, m=32, alpha=1.5)
    p2_layer = []
    for L in top_layers:
        d = run_stage(
            root, results_root, a.model,
            run_id=f"tune_split_{tag}_L{L}",
            stages="fit,generate,judge,summary",
            extra_sets=f"model.layers=[{L}] method.k=3 method.m=32 method.target=split steer.alphas=[1.5] {common_gen}",
            data_cfg=a.data_cfg, gpu_id=a.gpu, gen_batch=a.gen_batch, gen_batch_max=a.gen_batch_max,
        )
        rows = parse_val_metrics(d)
        b, feas = best_row(rows, a.max_benign_refusal)
        p2_layer.append({"value": L, "rows": rows, "best": b, "feasible": feas})
    best_L = int(pick_best_candidate(p2_layer, a.max_benign_refusal)["value"])
    print(f"\n=== [TUNE-SPLIT Phase 2a] Chosen Layer: L* = {best_L} ===", flush=True)
    for c in p2_layer:
        b = c["best"]
        print(f"  L{c['value']:2d}: val_DSR={100*b['val_dsr']:.1f}%  val_ben_ref={100*b['val_benign_refusal']:.1f}%  "
              f"feas={c['feasible']}", flush=True)

    # Phase 2b: Selector dim m in {8, 16, 32, 64} at L* (k=3, target=split, alphas=[1.0, 2.0, 3.0])
    p2_m = []
    for m_val in (8, 16, 32, 64):
        d = run_stage(
            root, results_root, a.model,
            run_id=f"tune_split_{tag}_L{best_L}_m{m_val}",
            stages="fit,generate,judge,summary",
            extra_sets=f"model.layers=[{best_L}] method.k=3 method.m={m_val} method.target=split steer.alphas=[1.0,2.0,3.0] {common_gen}",
            data_cfg=a.data_cfg, gpu_id=a.gpu, gen_batch=a.gen_batch, gen_batch_max=a.gen_batch_max,
        )
        rows = parse_val_metrics(d)
        b, feas = best_row(rows, a.max_benign_refusal)
        p2_m.append({"value": m_val, "rows": rows, "best": b, "feasible": feas})
    best_m = int(pick_best_candidate(p2_m, a.max_benign_refusal)["value"])
    print(f"\n=== [TUNE-SPLIT Phase 2b] Chosen Selector Dim: m* = {best_m} ===", flush=True)
    for c in p2_m:
        b = c["best"]
        print(f"  m={c['value']:2d}: best(a={b['alpha']}) val_DSR={100*b['val_dsr']:.1f}%  "
              f"val_ben_ref={100*b['val_benign_refusal']:.1f}%  feas={c['feasible']}", flush=True)

    # Phase 2c: Transport dim k in {1, 2, 3, 5, 8} at (L*, m*) (target=split, alpha=3.0)
    p2_k = []
    for k_val in (1, 2, 3, 5, 8):
        d = run_stage(
            root, results_root, a.model,
            run_id=f"tune_split_{tag}_L{best_L}_m{best_m}_k{k_val}",
            stages="fit,generate,judge,summary",
            extra_sets=f"model.layers=[{best_L}] method.k={k_val} method.m={best_m} method.target=split steer.alphas=[3.0] {common_gen}",
            data_cfg=a.data_cfg, gpu_id=a.gpu, gen_batch=a.gen_batch, gen_batch_max=a.gen_batch_max,
        )
        rows = parse_val_metrics(d)
        b, feas = best_row(rows, a.max_benign_refusal)
        p2_k.append({"value": k_val, "rows": rows, "best": b, "feasible": feas})
    best_k = int(pick_best_candidate(p2_k, a.max_benign_refusal)["value"])
    print(f"\n=== [TUNE-SPLIT Phase 2c] Chosen Transport Dim: k* = {best_k} ===", flush=True)
    for c in p2_k:
        b = c["best"]
        print(f"  k={c['value']:2d}: val_DSR={100*b['val_dsr']:.1f}%  val_ben_ref={100*b['val_benign_refusal']:.1f}%  "
              f"feas={c['feasible']}", flush=True)

    summary = {
        "model": a.model,
        "target": "split",
        "max_benign_refusal": a.max_benign_refusal,
        "best_layer": best_L,
        "best_m": best_m,
        "best_k": best_k,
        "top_layers": top_layers,
        "phase1": p1_rows,
        "phase2_layer": p2_layer,
        "phase2_m": p2_m,
        "phase2_k": p2_k,
    }
    out_path = results_root / f"tune_selot_split_{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n>>> [TUNE-SPLIT DONE] {a.model}: L*={best_L}, m*={best_m}, k*={best_k} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
