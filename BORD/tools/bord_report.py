"""Unified BORD evaluation report & Theorem 1-5 verification dashboard (GPT-2 vs WASD).

Evaluates and compares ALL candidates:
  Base Student | Phase-1 Expert 0..K-1 | Phase-1 Merged Subspace Sum (all / best lam*) |
  Phase-1 Merged (TIES) | Phase-2 Final
and automatically summarizes Phase-1/Phase-2 training diagnostics + Bridge Theorem 4.6
metrics so you can verify every hypothesis and draw conclusions directly from the log.
"""

import argparse
import json
import os
import re

COLUMNS = ["Dolly", "SelfInst", "Vicuna", "S-NI", "UnNI"]
SUMMARY_KEYS = ["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"]

TEACHER = [26.93, 14.77, 16.43, 27.19, 31.43]

WASD_TABLE3 = {  # protocol B
    "GKD": [23.86, 11.21, 14.63, 19.43, 22.28],
    "TAID": [25.44, 12.55, 16.65, 24.45, 26.70],
    "DistiLLM (SKL)": [25.39, 12.42, 16.21, 25.13, 26.94],
    "DistiLLM (SRKL)": [25.10, 12.01, 17.40, 25.39, 26.40],
    "ABKD": [26.15, 12.56, 17.24, 27.07, 29.03],
    "CSD": [25.91, 12.97, 16.80, 26.90, 28.51],
    "AMiD": [26.39, 14.18, 16.81, 29.11, 30.78],
    "WASD": [27.07, 14.34, 17.25, 29.60, 31.86],
}

WASD_TABLE2 = {  # protocol A
    "KL": [23.33, 10.43, 15.34, 17.42, 19.34],
    "RKL": [24.62, 11.31, 15.97, 21.42, 23.82],
    "Sym-KL": [23.32, 10.81, 15.41, 20.12, 21.23],
    "Jeffrey": [22.84, 10.84, 15.30, 20.57, 22.66],
    "TV": [24.08, 10.83, 14.68, 25.57, 27.51],
    "GJS": [24.64, 11.64, 14.96, 24.31, 26.09],
    "SKL": [24.51, 12.00, 15.00, 20.26, 22.83],
    "SRKL": [24.68, 12.60, 15.15, 22.39, 24.26],
    "alpha-beta": [24.05, 10.88, 15.87, 19.31, 21.50],
    "CSD": [25.06, 12.75, 16.42, 25.86, 27.19],
    "WASD": [25.60, 12.88, 15.98, 28.63, 29.27],
}

LINE = re.compile(r"^\s*(\S+)\s*\|\s*([0-9.]+)\s*\(([0-9.]+)\)")


def read_summary(path):
    means, stds = {}, {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = LINE.match(line)
            if match:
                means[match.group(1)] = float(match.group(2))
                stds[match.group(1)] = float(match.group(3))
    missing = [k for k in SUMMARY_KEYS if k not in means]
    if missing:
        raise SystemExit(f"{path} lacks {missing}")
    return [means[k] for k in SUMMARY_KEYS], [stds[k] for k in SUMMARY_KEYS]


_METRIC_KEYS = [
    "loss", "ds_loss", "lm_loss", "pt_loss", "grad_norm", "sgo_frac", "adaptive_threshold",
    "l_group_rkl", "l_rkl", "jsd_top", "gamma", "r_bi_ortho", "a_ortho", "b_ortho",
    "q_rest_mean", "q_rest_max", "p_rest_mean", "rkl_expert_min", "rkl_expert_max",
    "rkl_expert_gap", "entropy_gain", "student_entropy", "teacher_entropy",
    "fkl_teacher", "rkl_anchor", "rkl_teacher", "beta", "lora_delta_rms",
]


def _load_jsonl(path):
    if not path or not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _summarize_window(rows, window, label_extra=None):
    if not window:
        return None
    out = {"num_logged_steps": len(rows), "tail_window": len(window)}
    if label_extra:
        out.update(label_extra)
    steps = [int(r["global_step"]) for r in window if "global_step" in r and r["global_step"] is not None]
    if steps:
        out["step_range"] = [min(steps), max(steps)]
    for k in _METRIC_KEYS:
        vals = [float(r[k]) for r in window if k in r and r[k] is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 6)
    return out


def read_tail_jsonl(path, tail=20):
    rows = _load_jsonl(path)
    if not rows:
        return None
    window = rows[-min(tail, len(rows)):]
    return _summarize_window(rows, window)


def read_step_window_jsonl(path, target_step, tail=20):
    rows = _load_jsonl(path)
    if not rows or target_step is None:
        return None
    target_step = int(target_step)
    eligible = [r for r in rows if int(r.get("global_step", 0)) <= target_step]
    if not eligible:
        eligible = rows[:min(tail, len(rows))]
    window = eligible[-min(tail, len(eligible)):]
    return _summarize_window(rows, window, label_extra={"selected_step": target_step})


def summarize_training_health(path):
    """Whole-run trajectory diagnostics: start vs end loss/FKL/entropy + SGO activation stats."""
    rows = _load_jsonl(path)
    if not rows:
        return None
    head = rows[:min(10, len(rows))]
    tail = rows[-min(20, len(rows)):]
    sgo_vals = [float(r["sgo_frac"]) for r in rows if "sgo_frac" in r and r["sgo_frac"] is not None]
    thr_vals = [float(r["adaptive_threshold"]) for r in rows if "adaptive_threshold" in r and r["adaptive_threshold"] is not None]
    gn_vals = [float(r["grad_norm"]) for r in rows if "grad_norm" in r and r["grad_norm"] is not None]
    out = {
        "num_logged_windows": len(rows),
        "max_global_step": max(int(r.get("global_step", 0)) for r in rows),
    }
    if sgo_vals:
        out["sgo_mean_frac"] = round(sum(sgo_vals) / len(sgo_vals), 6)
        out["sgo_max_frac"] = round(max(sgo_vals), 6)
        out["sgo_nonzero_windows"] = sum(1 for v in sgo_vals if v > 0.0)
    if thr_vals:
        out["adaptive_threshold_init"] = round(thr_vals[0], 4)
        out["adaptive_threshold_max"] = round(max(thr_vals), 4)
    if gn_vals:
        out["grad_norm_mean"] = round(sum(gn_vals) / len(gn_vals), 4)
        out["grad_norm_max"] = round(max(gn_vals), 4)
    for key in ("loss", "ds_loss", "pt_loss", "fkl_teacher", "rkl_anchor", "rkl_teacher", "l_rkl", "jsd_top", "student_entropy", "teacher_entropy"):
        hv = [float(r[key]) for r in head if key in r and r[key] is not None]
        tv = [float(r[key]) for r in tail if key in r and r[key] is not None]
        if hv and tv:
            h_m = sum(hv) / len(hv)
            t_m = sum(tv) / len(tv)
            out[f"{key}_start"] = round(h_m, 4)
            out[f"{key}_end"] = round(t_m, 4)
            out[f"{key}_delta"] = round(t_m - h_m, 4)
    return out


def summarize_val_scores(path, selected_step=None):
    if not path or not os.path.isfile(path):
        return None
    raw = json.load(open(path, encoding="utf-8"))
    ordered = sorted(((int(k), v) for k, v in raw.items() if str(k).isdigit()), key=lambda kv: kv[0])
    if not ordered:
        return None
    losses = [(s, float(v["avg_loss"])) for s, v in ordered if "avg_loss" in v and v["avg_loss"] is not None]
    rouges = [(s, float(v["rougeL"])) for s, v in ordered if "rougeL" in v and v["rougeL"] is not None]
    out = {
        "num_evals": len(ordered),
        "selected_step": int(selected_step) if selected_step is not None else None,
        "trajectory": [
            {
                "step": s,
                "avg_loss": round(float(v["avg_loss"]), 4) if "avg_loss" in v and v["avg_loss"] is not None else None,
                "rougeL": round(float(v["rougeL"]), 4) if "rougeL" in v and v["rougeL"] is not None else None,
            }
            for s, v in ordered
        ],
    }
    if losses:
        min_l = min(losses, key=lambda x: x[1])
        out["step0_avg_loss"] = round(losses[0][1], 4)
        out["min_avg_loss"] = round(min_l[1], 4)
        out["min_avg_loss_step"] = min_l[0]
        out["final_avg_loss"] = round(losses[-1][1], 4)
    if rouges:
        max_r = max(rouges, key=lambda x: x[1])
        out["step0_rougeL"] = round(rouges[0][1], 4)
        out["best_rougeL"] = round(max_r[1], 4)
        out["best_rougeL_step"] = max_r[0]
        out["final_rougeL"] = round(rouges[-1][1], 4)
    return out


def read_eval_gen_lengths(logs_dir):
    """Parse average generated token lengths per benchmark from 5_eval_*.log files."""
    if not logs_dir or not os.path.isdir(logs_dir):
        return None
    pat = re.compile(r"\[seed=\d+\]\s+test\s*\|\s*name:\s*(\S+)\s*\|.*?avg\.\s*gen\s*lenth:\s*([0-9.]+)")
    bench_order = ["dolly", "self_inst", "vicuna", "sinst_11_", "uinst_11_"]
    out = {}
    for fname in sorted(os.listdir(logs_dir)):
        if not (fname.startswith("5_eval_") and fname.endswith(".log")):
            continue
        by_b = {b: [] for b in bench_order}
        with open(os.path.join(logs_dir, fname), encoding="utf-8", errors="replace") as handle:
            for line in handle:
                m = pat.search(line)
                if m and m.group(1) in by_b:
                    by_b[m.group(1)].append(float(m.group(2)))
        if any(by_b.values()):
            means = {b: round(sum(vs) / len(vs), 2) for b, vs in by_b.items() if vs}
            means["avg"] = round(sum(means.values()) / len(means), 2)
            out[fname] = means
    return out or None


def avg(values):
    return sum(values) / len(values)


def _classify_run(label):
    low = label.lower()
    if "base" in low:
        return "base"
    if "expert" in low:
        return "expert"
    if "merged" in low and "sum" in low:
        return "merged_sum_best" if "best" in low or "lam*" in low else "merged_sum"
    if "merged" in low and "ties" in low:
        return "merged_ties"
    if "phase-2" in low or "phase 2" in low or "final" in low or "bord" in low:
        return "final"
    return "other"


def compute_gain_breakdown(ours):
    by_role = {"base": None, "experts": [], "merged_sums": [], "merged_sum_best": None, "merged_ties": None, "final": None}
    for run in ours:
        role = _classify_run(run["label"])
        if role == "expert":
            by_role["experts"].append(run)
        elif role == "merged_sum_best":
            by_role["merged_sum_best"] = run
            by_role["merged_sums"].append(run)
        elif role == "merged_sum":
            by_role["merged_sums"].append(run)
        elif role in by_role and by_role[role] is None:
            by_role[role] = run

    gains = {}
    base = by_role["base"]
    experts = by_role["experts"]
    m_sum = by_role["merged_sum_best"] or (max(by_role["merged_sums"], key=lambda r: r["avg"]) if by_role["merged_sums"] else None)
    m_ties = by_role["merged_ties"]
    final = by_role["final"]

    if experts:
        exp_avgs = [e["avg"] for e in experts]
        mean_exp = sum(exp_avgs) / len(exp_avgs)
        best_exp = max(experts, key=lambda e: e["avg"])
        gains["experts_mean_avg_rougeL"] = round(mean_exp, 4)
        gains["experts_best_label"] = best_exp["label"]
        gains["experts_best_avg_rougeL"] = round(best_exp["avg"], 4)
        gains["experts_spread_avg_rougeL"] = round(max(exp_avgs) - min(exp_avgs), 4)
        if base is not None:
            gains["delta_phase1_mean_vs_base"] = round(mean_exp - base["avg"], 4)
            gains["delta_phase1_best_vs_base"] = round(best_exp["avg"] - base["avg"], 4)
        if m_sum is not None:
            gains["delta_subspace_sum_vs_mean_expert"] = round(m_sum["avg"] - mean_exp, 4)
            gains["delta_subspace_sum_vs_best_expert"] = round(m_sum["avg"] - best_exp["avg"], 4)
    if m_sum is not None and m_ties is not None:
        gains["delta_subspace_sum_vs_ties"] = round(m_sum["avg"] - m_ties["avg"], 4)
    if final is not None and m_sum is not None:
        gains["delta_phase2_refine_vs_subspace_sum"] = round(final["avg"] - m_sum["avg"], 4)
    if final is not None and base is not None:
        gains["delta_total_final_vs_base"] = round(final["avg"] - base["avg"], 4)
    return gains


def build_theorem_verdicts(p1_stats, bridge, gains, p2_health=None, protocol="B"):
    """Build explicit PASS/WARN verdicts for Theorems 1-5 + Phase-2 health checks."""
    verdicts = []
    if p1_stats:
        p_rest = p1_stats.get("p_rest_mean")
        q_rest = p1_stats.get("q_rest_mean")
        q_max = p1_stats.get("q_rest_max")
        gamma = p1_stats.get("gamma", 0.5)
        rkl_gap = p1_stats.get("rkl_expert_gap")
        if p_rest is not None and q_rest is not None:
            bound = p_rest / max(1e-6, 1.0 - gamma * p_rest)
            ok = (q_rest <= p_rest * 1.15 + 0.005) and (q_max is None or q_max <= bound * 1.25 + 0.01)
            verdicts.append((
                "Theorem 4.3 (Anti-Tail Bound)",
                "PASS" if ok else "WARN",
                f"q_rest_mean={q_rest:.4f} vs p_rest={p_rest:.4f}; q_rest_max={q_max:.4f} vs bound={bound:.4f}; rkl_expert_gap={rkl_gap:.4f}",
            ))
        jsd = p1_stats.get("jsd_top")
        eg = p1_stats.get("entropy_gain")
        if jsd is not None:
            ok = jsd > 1e-4
            verdicts.append((
                "Theorem 4.1 & Prop 4.5 (Mode Splitting)",
                "PASS" if ok else "WARN",
                f"jsd={jsd:.5f}, entropy_gain={eg:.5f}, gamma={gamma:.3f}",
            ))
    if bridge:
        a_o = bridge.get("a_ortho_mean", 1.0)
        b_o = bridge.get("b_ortho_mean", 1.0)
        pyth = bridge.get("pythagoras_norm_ratio", 0.0)
        rk = bridge.get("svd_effective_rank_retention", 0.0)
        ok = (pyth >= 0.85) and (a_o < 0.05) and (b_o < 0.05)
        verdicts.append((
            "Theorem 4.6 (Bi-Orthogonal Merge)",
            "PASS" if ok else "WARN",
            f"a_ortho={a_o:.5f}, b_ortho={b_o:.5f}, pythagoras_ratio={pyth:.4f} (ideal ~1.0), svd_rank_retention={rk:.4f}",
        ))
    if "delta_subspace_sum_vs_mean_expert" in gains:
        d_m = gains["delta_subspace_sum_vs_mean_expert"]
        d_t = gains.get("delta_subspace_sum_vs_ties")
        ok = d_m >= -0.3
        extra = f", vs_TIES={d_t:+.2f}" if d_t is not None else ""
        verdicts.append((
            "Bridge Merge Quality (No Loss Barrier)",
            "PASS" if ok else "WARN",
            f"SubspaceSum - Mean(Experts) = {d_m:+.2f}{extra}",
        ))
    if "delta_phase2_refine_vs_subspace_sum" in gains:
        d_p2 = gains["delta_phase2_refine_vs_subspace_sum"]
        d_tot = gains.get("delta_total_final_vs_base")
        ok = d_p2 >= 0.0
        extra = f", Total_vs_Base={d_tot:+.2f}" if d_tot is not None else ""
        verdicts.append((
            "Prop 4.7 (Phase-2 Group-Mixture Consolidation)",
            "PASS" if ok else "WARN",
            f"Phase2 - SubspaceSum = {d_p2:+.2f}{extra}",
        ))
    if p2_health:
        fkl_d = p2_health.get("fkl_teacher_delta")
        sgo_m = p2_health.get("sgo_mean_frac", 0.0)
        thr_m = p2_health.get("adaptive_threshold_max", 0.0)
        ent_end = p2_health.get("student_entropy_end")
        fkl_ok = (fkl_d is not None and fkl_d < -0.15)
        sgo_ok = (protocol != "B") or (thr_m > 0.0 and sgo_m > 0.0)
        ok = fkl_ok and sgo_ok
        verdicts.append((
            "Phase-2 Optimization & SGO Health",
            "PASS" if ok else "WARN",
            f"fkl_delta={fkl_d}, sgo_mean={sgo_m:.3f}, max_thr={thr_m:.2f}, student_H_end={ent_end}",
        ))
    return verdicts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["A", "B"], default="B")
    parser.add_argument("--run", action="append", required=True, help="label=path/to/summary.txt")
    parser.add_argument("--out", required=True, help="output path without extension (.md and .json)")
    parser.add_argument("--bridge-diagnostics", default=None)
    parser.add_argument("--phase1-metrics", default=None)
    parser.add_argument("--phase2-metrics", default=None)
    parser.add_argument("--phase1-step-file", default=None)
    parser.add_argument("--phase2-best-step", default=None)
    parser.add_argument("--phase1-val-scores", default=None)
    parser.add_argument("--phase2-val-scores", default=None)
    parser.add_argument("--eval-logs-dir", default=None)
    parser.add_argument("--run-config", default=None)
    parser.add_argument("--selection-json", default=None)
    parser.add_argument("--analysis-out", default=None)
    args = parser.parse_args()

    table = WASD_TABLE3 if args.protocol == "B" else WASD_TABLE2
    ref_name = "Table 3" if args.protocol == "B" else "Table 2"
    wasd = table["WASD"]

    ours = []
    for item in args.run:
        label, path = item.rsplit("=", 1)
        means, stds = read_summary(path)
        ours.append({
            "label": label,
            "role": _classify_run(label),
            "summary": os.path.abspath(path),
            "mean": means,
            "std": stds,
            "avg": round(avg(means), 4),
        })

    bridge = json.load(open(args.bridge_diagnostics, encoding="utf-8")) if args.bridge_diagnostics and os.path.isfile(args.bridge_diagnostics) else None
    selection = json.load(open(args.selection_json, encoding="utf-8")) if args.selection_json and os.path.isfile(args.selection_json) else None
    run_cfg = json.load(open(args.run_config, encoding="utf-8")) if args.run_config and os.path.isfile(args.run_config) else None
    p1_selected_step = None
    if args.phase1_step_file and os.path.isfile(args.phase1_step_file):
        txt = open(args.phase1_step_file, encoding="utf-8").read().strip()
        if txt.isdigit():
            p1_selected_step = int(txt)
    p2_selected_step = int(args.phase2_best_step) if args.phase2_best_step and str(args.phase2_best_step).isdigit() else None

    p1_stats = read_tail_jsonl(args.phase1_metrics)
    p1_sel_stats = read_step_window_jsonl(args.phase1_metrics, p1_selected_step) if p1_selected_step is not None else None
    p1_health = summarize_training_health(args.phase1_metrics)
    p2_stats = read_tail_jsonl(args.phase2_metrics)
    p2_sel_stats = read_step_window_jsonl(args.phase2_metrics, p2_selected_step) if p2_selected_step is not None else None
    p2_health = summarize_training_health(args.phase2_metrics)
    p1_val = summarize_val_scores(args.phase1_val_scores, selected_step=p1_selected_step)
    p2_val = summarize_val_scores(args.phase2_val_scores, selected_step=p2_selected_step)
    gen_lengths = read_eval_gen_lengths(args.eval_logs_dir)

    gains = compute_gain_breakdown(ours)
    verdicts = build_theorem_verdicts(p1_sel_stats or p1_stats, bridge, gains, p2_health=p2_health, protocol=args.protocol)

    lines = [
        f"# BORD ROUGE-L vs WASD {ref_name} (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, protocol {args.protocol})",
        "",
        "Mean ± std over evaluation seeds 10, 20, 30, 40, 50. Paper rows from WASD (arXiv:2610.07706).",
        "",
        "| Method | " + " | ".join(COLUMNS) + " | Avg |",
        "|---|" + "---:|" * (len(COLUMNS) + 1),
        "| Teacher (paper) | " + " | ".join(f"{v:.2f}" for v in TEACHER) + f" | {avg(TEACHER):.2f} |",
    ]
    for name, values in table.items():
        lines.append(f"| {name} (paper) | " + " | ".join(f"{v:.2f}" for v in values) + f" | {avg(values):.2f} |")
    for run in ours:
        cells = [f"**{m:.2f}** ± {s:.2f}" for m, s in zip(run["mean"], run["std"])]
        lines.append(f"| **{run['label']}** | " + " | ".join(cells) + f" | **{run['avg']:.2f}** |")

    lines += ["", "## Difference from WASD (paper)", ""]
    lines.append("| Method | " + " | ".join(COLUMNS) + " | Avg |")
    lines.append("|---|" + "---:|" * (len(COLUMNS) + 1))
    for run in ours:
        deltas = [m - w for m, w in zip(run["mean"], wasd)]
        lines.append(f"| {run['label']} | " + " | ".join(f"{d:+.2f}" for d in deltas) + f" | {run['avg'] - avg(wasd):+.2f} |")

    if verdicts:
        lines += ["", "## BORD Theorem Verification & Conclusion Dashboard", ""]
        lines.append("| Check | Status | Measured Evidence |")
        lines.append("|---|---|---|")
        for check, status, detail in verdicts:
            lines.append(f"| {check} | **{status}** | `{detail}` |")

    if gains:
        lines += ["", "## Stage-by-Stage Gain Breakdown (Avg ROUGE-L)", ""]
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for k, v in gains.items():
            val_str = f"{v:+.2f}" if isinstance(v, float) and k.startswith("delta_") else (f"{v:.2f}" if isinstance(v, float) else str(v))
            lines.append(f"| `{k}` | {val_str} |")

    if bridge is not None:
        lines += [
            "",
            "## Phase-1 Bridge & Bi-Orthogonal Subspace Sum Diagnostics",
            "",
            f"- `a_ortho_mean={bridge.get('a_ortho_mean')}`, `b_ortho_mean={bridge.get('b_ortho_mean')}`, `bi_ortho_total={bridge.get('bi_ortho_total')}`",
            f"- `pythagoras_norm_ratio={bridge.get('pythagoras_norm_ratio')}` (ideal ~1.0 = zero cancellation), `svd_effective_rank_retention={bridge.get('svd_effective_rank_retention')}`",
            f"- Mean pairwise expert cosine (global): `{bridge.get('mean_pairwise_cosine_global')}`",
            f"- Expert relative norms `||dW_k||/||W_0||`: `{bridge.get('expert_rel_norms')}` | `cos(sum, experts)={bridge.get('cos_sum_vs_experts')}`",
        ]
        if selection:
            lines.append(f"- Selected Bridge init: `{selection.get('student_init_name')}` (`lam*={selection.get('best_sum_lambda')}`), Phase-2 anchor: `{selection.get('p2_anchor')}`")

    if p1_sel_stats:
        lines += [f"", f"## Phase-1 Selected Checkpoint Diagnostics (step {p1_selected_step})", "", f"```json\n{json.dumps(p1_sel_stats, indent=2)}\n```"]
    if p1_stats:
        lines += ["", "## Phase-1 Training Tail-Window Diagnostics", "", f"```json\n{json.dumps(p1_stats, indent=2)}\n```"]
    if p1_health:
        lines += ["", "## Phase-1 Whole-Run Health & SGO Summary", "", f"```json\n{json.dumps(p1_health, indent=2)}\n```"]
    if p2_sel_stats:
        lines += [f"", f"## Phase-2 Selected Checkpoint Diagnostics (step {p2_selected_step})", "", f"```json\n{json.dumps(p2_sel_stats, indent=2)}\n```"]
    if p2_stats:
        lines += ["", "## Phase-2 Training Tail-Window Diagnostics", "", f"```json\n{json.dumps(p2_stats, indent=2)}\n```"]
    if p2_health:
        lines += ["", "## Phase-2 Whole-Run Health & SGO Summary", "", f"```json\n{json.dumps(p2_health, indent=2)}\n```"]
    if gen_lengths:
        lines += ["", "## Evaluation Generation Lengths (tokens)", "", f"```json\n{json.dumps(gen_lengths, indent=2)}\n```"]

    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w", encoding="utf-8") as handle:
        handle.write(text)

    payload = {
        "protocol": args.protocol,
        "reference": f"WASD {ref_name}",
        "run_config": run_cfg,
        "paper": table,
        "teacher_paper": TEACHER,
        "runs": ours,
        "gain_breakdown": gains,
        "theorem_verdicts": [{"check": c, "status": s, "detail": d} for c, s, d in verdicts],
        "bridge_diagnostics": bridge,
        "selection": selection,
        "phase1_selected_step_metrics": p1_sel_stats,
        "phase1_tail_metrics": p1_stats,
        "phase1_health": p1_health,
        "phase1_val_summary": p1_val,
        "phase2_selected_step_metrics": p2_sel_stats,
        "phase2_tail_metrics": p2_stats,
        "phase2_health": p2_health,
        "phase2_val_summary": p2_val,
        "eval_gen_lengths": gen_lengths,
    }
    with open(args.out + ".json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    if args.analysis_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.analysis_out)), exist_ok=True)
        with open(args.analysis_out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    print(text)


if __name__ == "__main__":
    main()
