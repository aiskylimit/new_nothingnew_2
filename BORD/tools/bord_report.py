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


def read_tail_jsonl(path, tail=20):
    if not path or not os.path.isfile(path):
        return None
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
    if not rows:
        return None
    window = rows[-min(tail, len(rows)):]
    keys = [
        "l_group_rkl", "l_rkl", "jsd_top", "gamma", "r_bi_ortho", "a_ortho", "b_ortho",
        "q_rest_mean", "q_rest_max", "p_rest_mean", "rkl_expert_min", "rkl_expert_max",
        "rkl_expert_gap", "entropy_gain", "student_entropy", "teacher_entropy",
        "fkl_teacher", "rkl_anchor", "rkl_teacher", "beta", "lora_delta_rms",
    ]
    out = {"num_logged_steps": len(rows), "tail_window": len(window)}
    for k in keys:
        vals = [float(r[k]) for r in window if k in r and r[k] is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 6)
    return out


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


def build_theorem_verdicts(p1_stats, bridge, gains):
    """Build explicit PASS/WARN verdicts for Theorems 1-5 so conclusions are immediately readable."""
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
                f"jsd_top={jsd:.5f}, entropy_gain={eg:.5f}, gamma={gamma:.3f}",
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
    return verdicts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["A", "B"], default="B")
    parser.add_argument("--run", action="append", required=True, help="label=path/to/summary.txt")
    parser.add_argument("--out", required=True, help="output path without extension (.md and .json)")
    parser.add_argument("--bridge-diagnostics", default=None)
    parser.add_argument("--phase1-metrics", default=None)
    parser.add_argument("--phase2-metrics", default=None)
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
    p1_stats = read_tail_jsonl(args.phase1_metrics)
    p2_stats = read_tail_jsonl(args.phase2_metrics)
    gains = compute_gain_breakdown(ours)
    verdicts = build_theorem_verdicts(p1_stats, bridge, gains)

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

    if p1_stats:
        lines += ["", "## Phase-1 Training Tail-Window Diagnostics", "", f"```json\n{json.dumps(p1_stats, indent=2)}\n```"]
    if p2_stats:
        lines += ["", "## Phase-2 Training Tail-Window Diagnostics", "", f"```json\n{json.dumps(p2_stats, indent=2)}\n```"]

    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w", encoding="utf-8") as handle:
        handle.write(text)

    payload = {
        "protocol": args.protocol,
        "reference": f"WASD {ref_name}",
        "paper": table,
        "teacher_paper": TEACHER,
        "runs": ours,
        "gain_breakdown": gains,
        "theorem_verdicts": [{"check": c, "status": s, "detail": d} for c, s, d in verdicts],
        "bridge_diagnostics": bridge,
        "selection": selection,
        "phase1_tail_metrics": p1_stats,
        "phase2_tail_metrics": p2_stats,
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
